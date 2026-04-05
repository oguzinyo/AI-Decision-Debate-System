"""Central configuration for the AI Decision Debate System."""

from pathlib import Path


# ── Paths ─────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
PDF_DIR = DATA_DIR / "pdfs"
CHROMA_PERSIST_DIR = DATA_DIR / "chroma"

# ── LLM Settings ─────────────────────────────────────────────
OLLAMA_MODELS = {
    "research": "gemma3:12b",
    "pro": "mistral-large-3:675b-cloud",
    "contra": "gpt-oss:120b-cloud",
    "evidence": "gemma3:12b",
    "judge": "gpt-oss:120b-cloud"
}
OLLAMA_AVAILABLE_MODELS = [
    "gpt-oss:120b-cloud", 
    "mistral-large-3:675b-cloud", 
    "gemma3:12b", 
    "deepseek-coder-v2:latest"
]
OLLAMA_BASE_URL = "http://localhost:11434"
LLM_TEMPERATURE = 0.7

# ── Retrieval Settings ────────────────────────────────────────
EMBEDDING_MODEL_NAME = "nomic-embed-text"
RETRIEVAL_TOP_K = 5
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

# ── Debate Settings ──────────────────────────────────────────
DEBATE_MAX_ROUNDS = 3
