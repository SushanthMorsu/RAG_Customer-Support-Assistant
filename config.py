"""
config.py — Central configuration for RAG Customer Support Assistant
"""

import os

try:
    from dotenv import load_dotenv
except ImportError:
    def load_dotenv(path=".env"):
        if not os.path.exists(path):
            return False

        with open(path, encoding="utf-8") as env_file:
            for line in env_file:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, value = line.split("=", 1)
                os.environ.setdefault(key.strip(), value.strip().strip("\"'"))

        return True

load_dotenv()

# ─── LLM (Groq) ───────────────────────────────────────────────────────────────
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "your-groq-api-key-here")
GROQ_MODEL   = "llama-3.3-70b-versatile"   # supported Groq chat model

# ─── Embedding & Vector Store ─────────────────────────────────────────────────
CHROMA_PERSIST_DIR = "./chroma_db"
COLLECTION_NAME    = "techcorp_kb"

# Chunking parameters
CHUNK_SIZE    = 500   # characters per chunk
CHUNK_OVERLAP = 100   # overlap to preserve context across chunks

# ─── Retrieval ────────────────────────────────────────────────────────────────
TOP_K_RESULTS         = 4     # number of chunks to retrieve per query
CONFIDENCE_THRESHOLD  = 0.40  # cosine-distance threshold below which we escalate

# ─── HITL Escalation ──────────────────────────────────────────────────────────
ESCALATION_KEYWORDS = [
    "refund", "lawsuit", "legal", "sue", "fraud", "hacked", "data breach",
    "account suspended wrongly", "critical", "urgent", "emergency",
    "escalate", "manager", "supervisor", "speak to human", "real person"
]

# ─── Knowledge Base ───────────────────────────────────────────────────────────
KNOWLEDGE_BASE_PATH = "./knowledge_base.txt"

# ─── Logging ──────────────────────────────────────────────────────────────────
LOG_LEVEL = "INFO"
