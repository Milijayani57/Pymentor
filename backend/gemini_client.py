"""
Tutor logic layer.

Builds the prompts and schemas for each tutor task (reranking, misconception
classification, hint generation, grounded answers, practice exercises), then
delegates the actual LLM call to llm_client.py which handles provider
fallback across Gemini, Groq, and OpenRouter.

This file is still named gemini_client.py so main.py imports keep working,
but under the hood it is a multi-provider system.
"""
import json
from typing import List, Dict, Optional

from pydantic import BaseModel

from misconceptions import MISCONCEPTIONS
import llm_client


# Pydantic schema for practice exercise structured output.
class PracticeExercise(BaseModel):
    question: str
    starter_code: str
    reference_solution: str


# ---------- Reranking ----------

def rerank(query: str, candidates: List[Dict], final_k: int = 4) -> List[Dict]:
    """Ask the LLM to rank candidate passages by relevance."""
    if not candidates:
        return []
    if len(candidates) <= final_k:
        return candidates

    numbered = "\n\n".join(
        f"[{i}] (from {c['source']}) {c['text'][:400]}"
        for i, c in enumerate(candidates)
    )
    prompt = f"""You are ranking documentation passages by how well they answer a Python question.

QUESTION: {query}

PASSAGES:
{numbered}

Return ONLY a JSON array of the {final_k} most relevant passage numbers, most relevant first.
Example format: [3, 0, 7, 1]
No other text."""

    raw = llm_client.generate_text(prompt, max_tokens=128)
    try:
        start = raw.find("[")
        end = raw.find("]", start)
        if start == -1 or end == -1:
            raise ValueError("no array")
        ids = json.loads(raw[start:end + 1])
        ids = [int(i) for i in ids if 0 <= int(i) < len(candidates)]
        if not ids:
            raise ValueError("empty")
        seen = set()
        ordered = []
        for i in ids:
            if i not in seen:
                seen.add(i)
                ordered.append(candidates[i])
        return ordered[:final_k]
    except Exception as e:
        print(f"[rerank] parse failed ({e}), using original order")
        return candidates[:final_k]


# ---------- Misconception classification ----------

def classify_misconception(code: str, stderr: str) -> Optional[str]:
    """Match a code + error pair to a misconception key. Returns the key or None."""
    if not code.strip():
        return None

    taxonomy_list = "\n".join(
        f"- {k}: {v['description']}" for k, v in MISCONCEPTIONS.items()
    )
    prompt = f"""Match this student's Python mistake to ONE key from the taxonomy below, or return "none" if no key fits.

TAXONOMY:
{taxonomy_list}

STUDENT CODE:
{code}

ERROR OUTPUT:
{stderr or "(no error, but code may still be wrong)"}

Return ONLY the key (for example: off_by_one_range) or the word none. No explanation."""

    raw = llm_client.generate_text(prompt, max_tokens=32).strip().lower()
    raw = raw.split()[0] if raw else ""
    raw = raw.strip(".,\"'`")
    if raw in MISCONCEPTIONS:
        return raw
    return None


# ---------- Hint generation (3 levels) ----------

def generate_hint(
    misconception_key: str,
    student_code: str,
    error_text: str,
    hint_level: str,
    context_passages: List[Dict],
) -> tuple:
    """
    Produce a hint at one of three levels. Returns (text, provider).
      nudge       - Socratic question, reveals nothing
      hint        - points at the line or concept but still no fix
      explanation - full explanation with corrected code
    """
    m = MISCONCEPTIONS.get(misconception_key, {})
    misconception_name = m.get("name", "a common Python mistake")
    socratic = m.get("socratic_question", "")

    context = "\n\n".join(
        f"From {c['source']} (p.{c.get('page', '?')}):\n{c['text'][:500]}"
        for c in context_passages[:2]
    ) if context_passages else "(no documentation retrieved)"

    style_rules = {
        "nudge": (
            "This is the FIRST hint. Reveal nothing about the fix. "
            "Ask a single Socratic question that makes the student think about "
            "the concept behind their mistake. Keep it warm but brief: 2 to 4 sentences. "
            "Do NOT show any code."
        ),
        "hint": (
            "This is the SECOND hint. The student asked for more help. "
            "Point to the specific line or concept that is wrong and explain why it is a problem, "
            "but do NOT give the fix or show corrected code. "
            "The student should still do the work. Keep it to 3 to 5 sentences. "
            "You may quote a tiny part of their code inline, but do not write the solution."
        ),
        "explanation": (
            "This is the FINAL hint. The student asked for the full explanation. Now give it all. "
            "Structure your response in three parts:\n"
            "1. One short paragraph explaining what went wrong and why (3 to 5 sentences).\n"
            "2. A ```python code block with the full corrected version.\n"
            "3. One or two sentences pointing out what changed and how to avoid this mistake next time.\n"
            "Finish the full response. Do not stop mid-sentence."
        ),
    }
    rule = style_rules.get(hint_level, style_rules["nudge"])

    prompt = f"""You are PyMentor, a patient Python tutor. A student made this mistake: {misconception_name}.

RELEVANT DOCUMENTATION:
{context}

STUDENT'S CODE:
```python
{student_code}
```

ERROR OUTPUT:
{error_text or "(code ran but output is wrong)"}

RULE FOR THIS RESPONSE:
{rule}

Socratic seed question you may adapt: {socratic}

Respond as the tutor. Do not mention which hint level you are on or that you are following a rule. Be warm and direct. Always complete your response fully."""

    text, provider = llm_client.generate_text_with_provider(prompt, max_tokens=1024)
    if not text:
        text = "I had trouble generating a hint. Try running your code and tell me the error message."
    return text, provider


# ---------- Grounded answer for chat ----------

def generate_grounded_answer(query: str, context_passages: List[Dict]) -> tuple:
    """Answer a Python question using documentation. Returns (text, provider)."""
    context = "\n\n".join(
        f"From {c['source']} (p.{c.get('page', '?')}):\n{c['text'][:600]}"
        for c in context_passages[:3]
    ) if context_passages else "(no documentation retrieved, answer from general Python knowledge)"

    prompt = f"""You are PyMentor, a Python tutor. Answer the student's question using the documentation below as your primary source. If the docs do not cover the question, say so briefly and then answer from general knowledge.

DOCUMENTATION:
{context}

STUDENT QUESTION: {query}

Rules:
- Keep your answer under 200 words.
- Include a short code example if helpful.
- Do not invent documentation, only cite what is shown above.
- Be encouraging but direct."""

    text, provider = llm_client.generate_text_with_provider(prompt, max_tokens=1536)
    if not text:
        text = "I could not generate an answer right now. Please try again."
    return text, provider


# ---------- Practice exercise generation ----------

def generate_practice_exercise(misconception_key: str) -> tuple:
    """Generate a practice problem. Returns (exercise_dict, provider)."""
    m = MISCONCEPTIONS.get(misconception_key, {})
    name = m.get("name", "a Python concept")

    prompt = f"""Create ONE short Python practice problem that targets this mistake: {name}.

Requirements:
- The reference solution must be fully self-contained and runnable as-is.
- Use only Python standard library features, no third-party packages.
- Keep the code under 15 lines.
- The starter code should have a clear TODO comment marking what the student writes.
- The question should be a single sentence describing the task.

Return a JSON object with exactly these keys:
  question (string): the task description, one sentence
  starter_code (string): Python starter code with a TODO comment
  reference_solution (string): complete runnable Python solution"""

    data, provider = llm_client.generate_json_with_provider(prompt, PracticeExercise, max_tokens=2048)
    if data and all(k in data for k in ("question", "starter_code", "reference_solution")):
        return data, provider

    fallback = {
        "question": f"Write a short program that avoids the following mistake: {name}.",
        "starter_code": "# TODO: write your code here\n",
        "reference_solution": "# (reference not available, please try again)\n",
    }
    return fallback, None