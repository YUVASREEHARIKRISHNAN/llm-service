import os
from dotenv import load_dotenv

load_dotenv()


def _list(v):
    return [x.strip().rstrip("/") for x in v.split(",") if x.strip()]


GEMINI_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
GROQ_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
NVIDIA_KEY = os.getenv("NVIDIA_API_KEY", "")
NVIDIA_MODEL = os.getenv(
    "NVIDIA_MODEL",
    "nvidia/nemotron-3.5-lightning-30b-a3b"
)
ORDER = _list(os.getenv("PROVIDER_ORDER", "gemini,groq,nvidia"))
# Only these websites may call the API from a browser (set your Vercel URL here).
ORIGINS = _list(os.getenv("ALLOWED_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000"))
CACHE_TTL = int(os.getenv("CACHE_TTL_SECONDS", "3600"))
CACHE_MAX = int(os.getenv("CACHE_MAX_ITEMS", "200"))
COOLDOWN = int(os.getenv("COOLDOWN_SECONDS", "60"))
