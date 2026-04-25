"""Configuration loader for PyMentor."""
import os
from dotenv import load_dotenv

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
FIREBASE_CREDENTIALS_PATH = os.getenv("FIREBASE_CREDENTIALS_PATH", "firebase_credentials.json")
JUDGE0_URL = os.getenv("JUDGE0_URL", "https://ce.judge0.com")
JWT_SECRET = os.getenv("JWT_SECRET", "dev_secret_change_me")
KNOWLEDGE_BASE_PATH = os.getenv("KNOWLEDGE_BASE_PATH", "../knowledge_base")

# Judge0 language ID for Python 3
JUDGE0_PYTHON_ID = 71

# Embedding model - small, CPU-friendly
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Gemini model. Using the "-latest" alias means this auto-resolves to the
# current free-tier Flash model and we do not have to edit code when Google
# rotates model names. Overridable via GEMINI_MODEL env var if needed.
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-flash-latest")

# Groq fallback (used when Gemini is rate-limited or down).
# Free tier: 1,000 requests/day on Llama 3.3 70B, 14,400/day on Llama 3.1 8B.
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

# OpenRouter fallback (used when both Gemini and Groq fail).
# Free tier: 50 requests/day on :free suffix models, OpenAI-compatible.
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "meta-llama/llama-3.3-70b-instruct:free")

# Retrieval settings
TOP_K_BM25 = 10
TOP_K_DENSE = 10
TOP_K_FINAL = 4

# Hint ladder:
#   nudge       - initial Socratic question shown automatically after submit-code
#   hint        - the student clicked "I need more help" once: points to the
#                 line or concept without giving the fix
#   explanation - the student clicked again: full explanation with corrected code
# After explanation the ladder ends and the button disappears.
HINT_LEVELS = ["nudge", "hint", "explanation"]