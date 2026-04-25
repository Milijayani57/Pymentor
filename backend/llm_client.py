"""
Multi-provider LLM client with automatic fallback.

Chain: Gemini (primary) -> Groq (backup 1) -> OpenRouter (backup 2)

When any provider returns a 429 (quota exhausted) or 503 (service unavailable),
we immediately try the next provider in the chain. Permanent errors (400, 401,
404 from an invalid key, etc.) are logged and skip to the next provider too,
since they won't heal on retry.

Groq and OpenRouter both expose OpenAI-compatible chat/completions endpoints,
so they share a single HTTP helper.
"""
import json
import time
from datetime import datetime
from typing import Optional, List, Dict

import requests
from google import genai
from google.genai import types as genai_types

import config


def _ts() -> str:
    """HH:MM:SS.mmm local timestamp for call tracing logs."""
    return datetime.now().strftime("%H:%M:%S.%f")[:-3]


# ----- Gemini client -----

_gemini_client = genai.Client(api_key=config.GEMINI_API_KEY) if config.GEMINI_API_KEY else None


def _describe_key(key: str, expected_prefix: str = "") -> str:
    """Return a safe, partial fingerprint of a key for logging."""
    if not key:
        return "MISSING"
    if expected_prefix and not key.startswith(expected_prefix):
        return f"present but WRONG FORMAT (expected prefix '{expected_prefix}', got '{key[:6]}...')"
    return f"configured ({key[:6]}...{key[-4:]}, len={len(key)})"


def _print_provider_summary():
    """Print a clear summary of which LLM providers are available."""
    print("[llm] Provider configuration:")
    print(f"[llm]   1. Gemini     -> {_describe_key(config.GEMINI_API_KEY, 'AIza')}")
    print(f"[llm]   2. Groq       -> {_describe_key(config.GROQ_API_KEY, 'gsk_')}")
    print(f"[llm]   3. OpenRouter -> {_describe_key(config.OPENROUTER_API_KEY, 'sk-or-')}")
    active = sum(1 for k in [config.GEMINI_API_KEY, config.GROQ_API_KEY, config.OPENROUTER_API_KEY] if k)
    if active == 0:
        print("[llm] WARNING: no providers configured, all LLM calls will return empty strings")
    elif active == 1:
        print("[llm] WARNING: only 1 provider configured, no fallback available if it fails")
    else:
        print(f"[llm] OK: {active} providers available, fallback chain active")


_print_provider_summary()


def _call_gemini(
    prompt: str,
    max_tokens: int,
    response_schema=None,
) -> Optional[str]:
    """
    Try Gemini once. Return text on success, None on failure.
    Raises ProviderQuotaError for 429 so the caller moves to the next provider.
    """
    if _gemini_client is None:
        return None

    cfg_args = {
        "max_output_tokens": max_tokens,
        "temperature": 0.3,
        "thinking_config": genai_types.ThinkingConfig(thinking_budget=0),
    }
    if response_schema is not None:
        cfg_args["response_mime_type"] = "application/json"
        cfg_args["response_schema"] = response_schema

    try:
        print(f"[{_ts()}] calling Gemini ({config.GEMINI_MODEL})...")
        t0 = time.time()
        resp = _gemini_client.models.generate_content(
            model=config.GEMINI_MODEL,
            contents=prompt,
            config=genai_types.GenerateContentConfig(**cfg_args),
        )
        elapsed = time.time() - t0
        text = (resp.text or "").strip()
        print(f"[{_ts()}] received from Gemini ({len(text)} chars in {elapsed:.2f}s)")
        # For structured output return the raw JSON text; caller parses.
        return text
    except Exception as e:
        msg = str(e)
        if "429" in msg or "RESOURCE_EXHAUSTED" in msg or "503" in msg or "UNAVAILABLE" in msg:
            print(f"[{_ts()}] Gemini failed (quota/overload), will fall back: {msg[:150]}")
            raise _ProviderUnavailable("gemini")
        print(f"[{_ts()}] Gemini failed (non-retriable): {msg[:150]}")
        raise _ProviderUnavailable("gemini")


# ----- OpenAI-compatible call (Groq and OpenRouter share this shape) -----

def _call_openai_compat(
    url: str,
    api_key: str,
    model: str,
    prompt: str,
    max_tokens: int,
    want_json: bool,
    provider_name: str,
    extra_headers: Optional[Dict] = None,
) -> Optional[str]:
    """
    Call any OpenAI-compatible chat/completions endpoint.
    Returns the assistant message content, or raises _ProviderUnavailable.
    """
    if not api_key:
        print(f"[{_ts()}] {provider_name} SKIPPED - no API key configured in .env")
        raise _ProviderUnavailable(provider_name)

    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    if extra_headers:
        headers.update(extra_headers)

    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.3,
    }
    if want_json:
        payload["response_format"] = {"type": "json_object"}

    try:
        print(f"[{_ts()}] calling {provider_name} ({model})...")
        t0 = time.time()
        resp = requests.post(url, headers=headers, json=payload, timeout=60)
        elapsed = time.time() - t0
    except requests.RequestException as e:
        print(f"[{_ts()}] {provider_name} network error: {e}")
        raise _ProviderUnavailable(provider_name)

    if resp.status_code == 429:
        retry = resp.headers.get("retry-after", "?")
        print(f"[{_ts()}] {provider_name} quota exhausted (retry-after: {retry}s), falling back")
        raise _ProviderUnavailable(provider_name)
    if resp.status_code >= 500:
        print(f"[{_ts()}] {provider_name} server error {resp.status_code}, falling back")
        raise _ProviderUnavailable(provider_name)
    if not resp.ok:
        print(f"[{_ts()}] {provider_name} error {resp.status_code}: {resp.text[:200]}")
        raise _ProviderUnavailable(provider_name)

    try:
        data = resp.json()
        text = data["choices"][0]["message"]["content"].strip()
        print(f"[{_ts()}] received from {provider_name} ({len(text)} chars in {elapsed:.2f}s)")
        return text
    except Exception as e:
        print(f"[{_ts()}] {provider_name} response parse failed: {e}")
        raise _ProviderUnavailable(provider_name)


def _call_groq(prompt: str, max_tokens: int, want_json: bool) -> Optional[str]:
    return _call_openai_compat(
        url="https://api.groq.com/openai/v1/chat/completions",
        api_key=config.GROQ_API_KEY,
        model=config.GROQ_MODEL,
        prompt=prompt,
        max_tokens=max_tokens,
        want_json=want_json,
        provider_name="Groq",
    )


def _call_openrouter(prompt: str, max_tokens: int, want_json: bool) -> Optional[str]:
    return _call_openai_compat(
        url="https://openrouter.ai/api/v1/chat/completions",
        api_key=config.OPENROUTER_API_KEY,
        model=config.OPENROUTER_MODEL,
        prompt=prompt,
        max_tokens=max_tokens,
        want_json=want_json,
        provider_name="OpenRouter",
        extra_headers={
            "HTTP-Referer": "https://pymentor.local",
            "X-Title": "PyMentor",
        },
    )


# ----- Internal signal used to move to the next provider -----

class _ProviderUnavailable(Exception):
    def __init__(self, name: str):
        super().__init__(name)
        self.name = name


# ----- Public entry points -----

def generate_text_with_provider(prompt: str, max_tokens: int = 1024) -> tuple:
    """
    Generate free-form text. Tries Gemini, then Groq, then OpenRouter.
    Returns a tuple (text, provider_name). Provider is None if all failed.
    """
    providers = [
        ("Gemini", lambda: _call_gemini(prompt, max_tokens)),
        ("Groq", lambda: _call_groq(prompt, max_tokens, want_json=False)),
        ("OpenRouter", lambda: _call_openrouter(prompt, max_tokens, want_json=False)),
    ]
    for name, fn in providers:
        try:
            result = fn()
            if result:
                if name != "Gemini":
                    print(f"[{_ts()}] served by {name} (fallback used)")
                return result, name
        except _ProviderUnavailable:
            continue
    print(f"[{_ts()}] ALL PROVIDERS FAILED - returning empty response")
    return "", None


def generate_text(prompt: str, max_tokens: int = 1024) -> str:
    """Back-compat wrapper returning just the text."""
    text, _ = generate_text_with_provider(prompt, max_tokens)
    return text


def generate_json_with_provider(prompt: str, schema, max_tokens: int = 2048) -> tuple:
    """
    Generate a JSON object matching `schema`. Returns (data, provider_name).
    Data is None and provider is None if all providers failed.
    """
    from pydantic import ValidationError

    schema_hint = ""
    try:
        props = schema.model_json_schema().get("properties", {})
        keys = list(props.keys())
        if keys:
            schema_hint = (
                "\n\nReturn a JSON object with exactly these keys: "
                + ", ".join(keys) + "."
            )
    except Exception:
        pass
    json_prompt = prompt + schema_hint

    providers = [
        ("Gemini", lambda: _call_gemini(prompt, max_tokens, response_schema=schema)),
        ("Groq", lambda: _call_groq(json_prompt, max_tokens, want_json=True)),
        ("OpenRouter", lambda: _call_openrouter(json_prompt, max_tokens, want_json=True)),
    ]

    for name, fn in providers:
        try:
            raw = fn()
        except _ProviderUnavailable:
            continue
        if not raw:
            continue
        raw = raw.replace("```json", "").replace("```", "").strip()
        try:
            data = json.loads(raw)
            parsed = schema(**data)
            if name != "Gemini":
                print(f"[{_ts()}] JSON served by {name} (fallback used)")
            return parsed.model_dump(), name
        except (json.JSONDecodeError, ValidationError, TypeError) as e:
            print(f"[{_ts()}] {name} JSON parse/validate failed: {e}")
            continue

    print(f"[{_ts()}] ALL JSON PROVIDERS FAILED - returning None")
    return None, None


def generate_json(prompt: str, schema, max_tokens: int = 2048) -> Optional[Dict]:
    """Back-compat wrapper returning just the data."""
    data, _ = generate_json_with_provider(prompt, schema, max_tokens)
    return data