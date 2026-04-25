"""
Firestore data layer.

Collections:
  users           - {email, password_hash, created_at}
  chats           - {user_id, role, content, created_at}
  misconceptions  - {user_id, key, count, last_seen}
  exercises      - {user_id, question, starter_code, solution, attempted, created_at}
"""
import os
from datetime import datetime, timezone
from typing import Optional, Dict, List

import firebase_admin
from firebase_admin import credentials, firestore
from google.cloud.firestore_v1.base_query import FieldFilter

import config


_db = None


def init_firebase():
    """Initialize the Firebase Admin SDK. Must be called once at startup."""
    global _db
    if _db is not None:
        return _db

    if not os.path.exists(config.FIREBASE_CREDENTIALS_PATH):
        print(f"[firebase] credentials file not found at {config.FIREBASE_CREDENTIALS_PATH}")
        print("[firebase] running in NO-DB mode - data will not persist")
        return None

    try:
        cred = credentials.Certificate(config.FIREBASE_CREDENTIALS_PATH)
        firebase_admin.initialize_app(cred)
        _db = firestore.client()
        print("[firebase] connected")
        return _db
    except Exception as e:
        print(f"[firebase] init failed: {e}")
        return None


def _now():
    return datetime.now(timezone.utc)


# ----- Users -----

def create_user(email: str, password_hash: str) -> Optional[str]:
    if _db is None:
        return None
    # Check uniqueness
    existing = _db.collection("users").where(filter=FieldFilter("email", "==", email)).limit(1).get()
    if existing:
        return None
    doc_ref = _db.collection("users").document()
    doc_ref.set({
        "email": email,
        "password_hash": password_hash,
        "created_at": _now(),
    })
    return doc_ref.id


def get_user_by_email(email: str) -> Optional[Dict]:
    if _db is None:
        return None
    docs = _db.collection("users").where(filter=FieldFilter("email", "==", email)).limit(1).get()
    for d in docs:
        data = d.to_dict()
        data["id"] = d.id
        return data
    return None


# ----- Chats -----

def save_chat_message(
    user_id: str,
    role: str,
    content: str,
    provider: Optional[str] = None,
    sources: Optional[List[Dict]] = None,
) -> Optional[str]:
    """
    Save a chat message and return its Firestore document ID (or None if DB off).
    The ID is what the frontend uses to attach feedback later.
    """
    if _db is None:
        return None
    doc = {
        "user_id": user_id,
        "role": role,
        "content": content,
        "created_at": _now(),
    }
    if provider:
        doc["provider"] = provider
    if sources:
        # Trim each source's snippet so we do not blow up the 1 MB doc limit
        trimmed = []
        for s in sources:
            trimmed.append({
                "source": s.get("source", ""),
                "page": s.get("page", 0),
                "snippet": (s.get("snippet") or "")[:500],
            })
        doc["sources"] = trimmed
    doc_ref = _db.collection("chats").document()
    doc_ref.set(doc)
    return doc_ref.id


def get_chat_history(user_id: str, limit: int = 50) -> List[Dict]:
    """
    Return chat messages for a user in chronological order, with doc IDs,
    provider, and saved sources attached.
    """
    if _db is None:
        return []
    docs = (_db.collection("chats")
            .where(filter=FieldFilter("user_id", "==", user_id))
            .get())
    items = []
    for d in docs:
        data = d.to_dict() or {}
        items.append({
            "id": d.id,
            "role": data.get("role"),
            "content": data.get("content"),
            "provider": data.get("provider"),
            "sources": data.get("sources") or [],
            "_ts": data.get("created_at"),
        })
    items.sort(key=lambda x: x["_ts"] or datetime.min.replace(tzinfo=timezone.utc))
    items = items[-limit:]
    return [
        {"id": it["id"], "role": it["role"], "content": it["content"],
         "provider": it["provider"], "sources": it["sources"]}
        for it in items
    ]


def clear_chat_history(user_id: str) -> int:
    """
    Delete all chat documents for a user, plus any feedback entries on those
    messages. Returns the number of chat docs deleted.
    """
    if _db is None:
        return 0
    docs = (_db.collection("chats")
            .where(filter=FieldFilter("user_id", "==", user_id))
            .get())
    count = 0
    batch = _db.batch()
    batch_count = 0
    for d in docs:
        batch.delete(d.reference)
        batch_count += 1
        count += 1
        if batch_count >= 400:
            batch.commit()
            batch = _db.batch()
            batch_count = 0
    if batch_count > 0:
        batch.commit()

    # Also clean up feedback docs for this user
    fb_docs = (_db.collection("feedback")
               .where(filter=FieldFilter("user_id", "==", user_id))
               .get())
    batch = _db.batch()
    batch_count = 0
    for d in fb_docs:
        batch.delete(d.reference)
        batch_count += 1
        if batch_count >= 400:
            batch.commit()
            batch = _db.batch()
            batch_count = 0
    if batch_count > 0:
        batch.commit()

    return count


# ----- Feedback -----

def set_feedback(user_id: str, message_id: str, value: str) -> bool:
    """
    Record the user's like or dislike for a given assistant message.
    value is one of 'like', 'dislike', or '' (empty to clear).
    Uses a composite doc ID so one user can only have one feedback per message.
    """
    if _db is None:
        return False
    if value not in ("like", "dislike", ""):
        return False
    doc_id = f"{user_id}__{message_id}"
    ref = _db.collection("feedback").document(doc_id)
    if value == "":
        ref.delete()
        return True
    ref.set({
        "user_id": user_id,
        "message_id": message_id,
        "value": value,
        "updated_at": _now(),
    })
    return True


def get_feedback_for_messages(user_id: str, message_ids: List[str]) -> Dict[str, str]:
    """
    Return a dict mapping message_id -> 'like' or 'dislike' for any feedback
    this user has set on the given messages. Missing messages are absent from
    the result (frontend treats that as 'no feedback').
    """
    if _db is None or not message_ids:
        return {}
    result = {}
    # Firestore 'in' queries are limited to 30 items in newer SDKs, 10 in older;
    # chunk to be safe.
    for i in range(0, len(message_ids), 10):
        chunk = message_ids[i:i + 10]
        doc_ids = [f"{user_id}__{mid}" for mid in chunk]
        # Use document-lookup rather than a query - faster and no index needed
        for doc_id in doc_ids:
            snap = _db.collection("feedback").document(doc_id).get()
            if snap.exists:
                data = snap.to_dict() or {}
                mid = data.get("message_id")
                val = data.get("value")
                if mid and val:
                    result[mid] = val
    return result


# ----- Misconceptions -----

def log_misconception(user_id: str, key: str):
    """Increment counter for this user + misconception key."""
    if _db is None:
        return
    doc_id = f"{user_id}__{key}"
    ref = _db.collection("misconceptions").document(doc_id)
    snap = ref.get()
    if snap.exists:
        ref.update({
            "count": (snap.to_dict().get("count", 0)) + 1,
            "last_seen": _now(),
        })
    else:
        ref.set({
            "user_id": user_id,
            "key": key,
            "count": 1,
            "last_seen": _now(),
        })


def get_user_misconceptions(user_id: str) -> List[Dict]:
    if _db is None:
        return []
    docs = (_db.collection("misconceptions")
            .where(filter=FieldFilter("user_id", "==", user_id))
            .get())
    return [{"key": d.get("key"), "count": d.get("count")} for d in docs]


# ----- Exercises -----

def save_exercise(user_id: str, question: str, starter_code: str, reference_solution: str) -> str:
    if _db is None:
        return ""
    doc_ref = _db.collection("exercises").document()
    doc_ref.set({
        "user_id": user_id,
        "question": question,
        "starter_code": starter_code,
        "reference_solution": reference_solution,
        "attempted": False,
        "created_at": _now(),
    })
    return doc_ref.id