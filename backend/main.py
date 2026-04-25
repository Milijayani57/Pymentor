"""
PyMentor FastAPI server.

Endpoints:
  POST /api/register           - create account
  POST /api/login              - get session token
  POST /api/chat               - answer a Python question (RAG + Gemini)
  POST /api/tutor/submit-code  - run code in Judge0, detect misconception, return nudge
  POST /api/tutor/next-hint    - get next hint level for the current problem
  POST /api/tutor/practice     - generate a practice exercise targeting a misconception
  GET  /api/history            - chat history
  GET  /api/misconceptions     - user's misconception profile
  GET  /api/health             - sanity check
"""
import hashlib
import hmac
import json
import time
from typing import Optional, List

import bcrypt
from fastapi import FastAPI, HTTPException, Header, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, EmailStr, Field

import config
import database
import gemini_client
import judge0_client
import misconceptions
from retrieval import HybridRetriever


# ---------- App setup ----------

app = FastAPI(title="PyMentor API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

retriever = HybridRetriever(config.KNOWLEDGE_BASE_PATH)


@app.on_event("startup")
def startup():
    print("[startup] initializing Firebase...")
    database.init_firebase()
    print("[startup] building retrieval index...")
    retriever.build()
    print("[startup] ready.")


# ---------- Simple token auth ----------

def make_token(user_id: str, email: str) -> str:
    """HMAC-signed token. Not production grade, but fine for a class project."""
    payload = f"{user_id}|{email}|{int(time.time())}"
    sig = hmac.new(
        config.JWT_SECRET.encode(),
        payload.encode(),
        hashlib.sha256,
    ).hexdigest()
    return f"{payload}|{sig}"


def verify_token(token: str) -> Optional[dict]:
    try:
        parts = token.split("|")
        if len(parts) != 4:
            return None
        user_id, email, ts, sig = parts
        payload = f"{user_id}|{email}|{ts}"
        expected = hmac.new(
            config.JWT_SECRET.encode(),
            payload.encode(),
            hashlib.sha256,
        ).hexdigest()
        if not hmac.compare_digest(sig, expected):
            return None
        return {"user_id": user_id, "email": email}
    except Exception:
        return None


def get_current_user(authorization: Optional[str] = Header(None)) -> dict:
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing auth token")
    token = authorization[7:]
    user = verify_token(token)
    if not user:
        raise HTTPException(status_code=401, detail="Invalid token")
    return user


# ---------- Request models ----------

class RegisterReq(BaseModel):
    email: str
    password: str = Field(min_length=6)


class LoginReq(BaseModel):
    email: str
    password: str


class ChatReq(BaseModel):
    message: str


class SubmitCodeReq(BaseModel):
    code: str
    stdin: Optional[str] = ""


class NextHintReq(BaseModel):
    misconception_key: str
    code: str
    error_text: Optional[str] = ""
    current_level: str  # nudge / hint / partial / solution


class PracticeReq(BaseModel):
    misconception_key: str


class FeedbackReq(BaseModel):
    message_id: str
    value: str  # 'like', 'dislike', or '' (empty to clear)


# ---------- Endpoints ----------

@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "retrieval_ready": retriever.is_ready(),
        "chunks_indexed": len(retriever.chunks) if retriever.is_ready() else 0,
    }


@app.post("/api/register")
def register(req: RegisterReq):
    if not req.email or "@" not in req.email:
        raise HTTPException(status_code=400, detail="Invalid email")
    pw_hash = bcrypt.hashpw(req.password.encode(), bcrypt.gensalt()).decode()
    user_id = database.create_user(req.email.lower(), pw_hash)
    if user_id is None:
        # Either Firestore is disabled or the email is taken
        if database._db is None:
            raise HTTPException(status_code=503, detail="Database not configured")
        raise HTTPException(status_code=400, detail="Email already registered")
    token = make_token(user_id, req.email.lower())
    return {"token": token, "email": req.email.lower()}


@app.post("/api/login")
def login(req: LoginReq):
    user = database.get_user_by_email(req.email.lower())
    if not user:
        raise HTTPException(status_code=401, detail="Invalid credentials")
    if not bcrypt.checkpw(req.password.encode(), user["password_hash"].encode()):
        raise HTTPException(status_code=401, detail="Invalid credentials")
    token = make_token(user["id"], user["email"])
    return {"token": token, "email": user["email"]}


@app.post("/api/chat")
def chat(req: ChatReq, user: dict = Depends(get_current_user)):
    """General Python Q&A grounded in the knowledge base."""
    query = req.message.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Empty message")

    # Retrieve + rerank
    candidates = retriever.retrieve(query, final_k=config.TOP_K_FINAL)
    if candidates:
        top_passages = gemini_client.rerank(query, candidates, final_k=config.TOP_K_FINAL)
    else:
        top_passages = []

    answer, provider = gemini_client.generate_grounded_answer(query, top_passages)

    # Build sources with a text snippet for the references popover
    sources = [
        {
            "source": p["source"],
            "page": p.get("page", 0),
            "snippet": (p.get("text") or "")[:500],
        }
        for p in top_passages
    ]

    # Save user message and assistant reply. The assistant message ID is what
    # the frontend will attach feedback to.
    database.save_chat_message(user["user_id"], "user", query)
    message_id = database.save_chat_message(
        user["user_id"], "assistant", answer,
        provider=provider, sources=sources,
    )

    return {
        "id": message_id,
        "answer": answer,
        "sources": sources,
        "provider": provider,
    }


@app.post("/api/tutor/submit-code")
def submit_code(req: SubmitCodeReq, user: dict = Depends(get_current_user)):
    """
    1. Run the code in Judge0.
    2. Detect misconceptions statically and from any error output.
    3. Return execution result + misconception info + an initial Socratic nudge.
    """
    code = req.code
    if not code.strip():
        raise HTTPException(status_code=400, detail="Empty code")

    # Execute
    result = judge0_client.run_python(code, stdin=req.stdin or "")

    # Detect
    static_keys = misconceptions.detect_static_misconceptions(code)
    error_text = result.get("stderr") or result.get("compile_output") or ""
    runtime_key = misconceptions.detect_from_error(error_text)

    key: Optional[str] = None
    if runtime_key:
        key = runtime_key
    elif static_keys:
        key = static_keys[0]
    elif error_text:
        # Fall back to Gemini classifier for the hard cases
        key = gemini_client.classify_misconception(code, error_text)

    hint = ""
    hint_provider = None
    misconception_info = None
    if key:
        database.log_misconception(user["user_id"], key)
        m = misconceptions.get_misconception(key)
        misconception_info = {"key": key, "name": m["name"]} if m else None

        # Retrieve docs for context and generate a nudge
        query = f"{m['name']} {error_text[:200] if error_text else ''}" if m else code[:200]
        candidates = retriever.retrieve(query, final_k=config.TOP_K_FINAL)
        context = gemini_client.rerank(query, candidates, final_k=2) if candidates else []
        hint, hint_provider = gemini_client.generate_hint(key, code, error_text, "nudge", context)

    return {
        "execution": result,
        "misconception": misconception_info,
        "hint": hint,
        "hint_level": "nudge" if hint else None,
        "provider": hint_provider,
    }


@app.post("/api/tutor/next-hint")
def next_hint(req: NextHintReq, user: dict = Depends(get_current_user)):
    """Advance the hint ladder: nudge -> hint -> explanation."""
    if req.current_level not in config.HINT_LEVELS:
        raise HTTPException(status_code=400, detail="Invalid hint level")
    idx = config.HINT_LEVELS.index(req.current_level)
    if idx >= len(config.HINT_LEVELS) - 1:
        next_level = config.HINT_LEVELS[-1]
    else:
        next_level = config.HINT_LEVELS[idx + 1]

    m = misconceptions.get_misconception(req.misconception_key)
    query = m["name"] if m else "Python error"
    candidates = retriever.retrieve(query, final_k=config.TOP_K_FINAL)
    context = gemini_client.rerank(query, candidates, final_k=2) if candidates else []

    hint, provider = gemini_client.generate_hint(
        req.misconception_key, req.code, req.error_text or "", next_level, context
    )
    return {"hint": hint, "hint_level": next_level, "provider": provider}


@app.post("/api/tutor/practice")
def practice(req: PracticeReq, user: dict = Depends(get_current_user)):
    """
    Generate a targeted practice exercise. Validate it by executing the
    reference solution in Judge0 before returning it to the student.
    """
    exercise, provider = gemini_client.generate_practice_exercise(req.misconception_key)

    # Validate
    ref = exercise.get("reference_solution", "")
    validation = judge0_client.run_python(ref)
    exercise["validated"] = validation["success"]
    exercise["validation_output"] = validation["stdout"][:300] if validation["success"] else validation["stderr"][:300]
    exercise["provider"] = provider

    ex_id = database.save_exercise(
        user["user_id"],
        exercise["question"],
        exercise["starter_code"],
        ref,
    )
    exercise["exercise_id"] = ex_id
    return exercise


@app.get("/api/history")
def history(user: dict = Depends(get_current_user)):
    """Return chat history with feedback state attached to each assistant message."""
    messages = database.get_chat_history(user["user_id"])
    # Look up feedback for assistant messages in one batch
    assistant_ids = [m["id"] for m in messages if m.get("role") == "assistant" and m.get("id")]
    feedback_map = database.get_feedback_for_messages(user["user_id"], assistant_ids) if assistant_ids else {}
    for m in messages:
        if m.get("role") == "assistant" and m.get("id") in feedback_map:
            m["feedback"] = feedback_map[m["id"]]
        else:
            m["feedback"] = None
    return {"messages": messages}


@app.delete("/api/history")
def clear_history(user: dict = Depends(get_current_user)):
    """Delete all chat messages for the current user."""
    deleted = database.clear_chat_history(user["user_id"])
    return {"deleted": deleted}


@app.post("/api/feedback")
def set_feedback(req: FeedbackReq, user: dict = Depends(get_current_user)):
    """Record like/dislike feedback on an assistant message."""
    if req.value not in ("like", "dislike", ""):
        raise HTTPException(status_code=400, detail="value must be 'like', 'dislike', or empty")
    if not req.message_id:
        raise HTTPException(status_code=400, detail="message_id required")
    ok = database.set_feedback(user["user_id"], req.message_id, req.value)
    if not ok:
        raise HTTPException(status_code=503, detail="Database not configured")
    return {"message_id": req.message_id, "value": req.value}


@app.get("/api/misconceptions")
def my_misconceptions(user: dict = Depends(get_current_user)):
    items = database.get_user_misconceptions(user["user_id"])
    # Attach human-readable names
    enriched = []
    for it in items:
        m = misconceptions.get_misconception(it["key"])
        enriched.append({
            "key": it["key"],
            "count": it["count"],
            "name": m["name"] if m else it["key"],
        })
    enriched.sort(key=lambda x: -x["count"])
    return {"items": enriched}


# ---------- Static frontend ----------


import os
_frontend_dir = os.path.join(os.path.dirname(__file__), "..", "frontend")
if os.path.isdir(_frontend_dir):
    app.mount("/", StaticFiles(directory=_frontend_dir, html=True), name="frontend")