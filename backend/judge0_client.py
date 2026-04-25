"""
Judge0 CE client for sandboxed Python execution.

Uses the free public endpoint at ce.judge0.com (no auth required).
Submissions are created, then polled until finished.
"""
import time
import base64
from typing import Dict

import requests

import config


def _b64(s: str) -> str:
    return base64.b64encode(s.encode("utf-8")).decode("ascii")


def _b64_decode(s: str) -> str:
    if not s:
        return ""
    try:
        return base64.b64decode(s).decode("utf-8", errors="replace")
    except Exception:
        return s


def run_python(source_code: str, stdin: str = "", time_limit: float = 3.0) -> Dict:
    """
    Execute Python code in Judge0 and return:
      {
        "stdout": str,
        "stderr": str,
        "compile_output": str,
        "status": str,     # e.g. "Accepted", "Runtime Error (NZEC)", "Time Limit Exceeded"
        "time": str,       # seconds as string, or ""
        "success": bool,   # True only if status == "Accepted"
      }
    """
    if not source_code.strip():
        return {"stdout": "", "stderr": "", "compile_output": "",
                "status": "No code", "time": "", "success": False}

    payload = {
        "source_code": _b64(source_code),
        "language_id": config.JUDGE0_PYTHON_ID,
        "stdin": _b64(stdin) if stdin else "",
        "cpu_time_limit": time_limit,
        "wall_time_limit": time_limit + 2,
        "memory_limit": 128000,  # 128 MB
    }

    try:
        create_resp = requests.post(
            f"{config.JUDGE0_URL}/submissions/?base64_encoded=true&wait=false",
            json=payload,
            timeout=15,
        )
        create_resp.raise_for_status()
        token = create_resp.json().get("token")
        if not token:
            return {"stdout": "", "stderr": "Judge0: no token returned",
                    "compile_output": "", "status": "Error", "time": "", "success": False}
    except requests.RequestException as e:
        return {"stdout": "", "stderr": f"Judge0 submission failed: {e}",
                "compile_output": "", "status": "Network Error", "time": "", "success": False}

    # Poll for result
    for _ in range(20):
        time.sleep(0.5)
        try:
            r = requests.get(
                f"{config.JUDGE0_URL}/submissions/{token}?base64_encoded=true&fields=stdout,stderr,compile_output,status,time",
                timeout=10,
            )
            r.raise_for_status()
            data = r.json()
        except requests.RequestException:
            continue

        status = (data.get("status") or {}).get("description", "Unknown")
        if status in ("In Queue", "Processing"):
            continue

        stdout = _b64_decode(data.get("stdout") or "")
        stderr = _b64_decode(data.get("stderr") or "")
        compile_output = _b64_decode(data.get("compile_output") or "")

        return {
            "stdout": stdout,
            "stderr": stderr,
            "compile_output": compile_output,
            "status": status,
            "time": data.get("time") or "",
            "success": status == "Accepted",
        }

    return {"stdout": "", "stderr": "Judge0: timed out waiting for result",
            "compile_output": "", "status": "Timeout", "time": "", "success": False}
