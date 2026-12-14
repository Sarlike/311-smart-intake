"""Paths, constants and secret lookup for 311 Smart Intake."""
import contextlib
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
MODELS = ROOT / "models"
EVAL_DIR = ROOT / "eval"

OPTIONS_PATH = DATA / "options.parquet"
DESCRIPTIONS_PATH = DATA / "option_descriptions.csv"
ZIPS_PATH = DATA / "zips.parquet"
EMBEDDINGS_PATH = DATA / "option_embeddings.npy"
RESOLUTION_MODEL_PATHS = {q: MODELS / f"resolution_p{int(q * 100)}.txt" for q in (0.25, 0.5, 0.75)}
RESOLUTION_CATEGORIES_PATH = MODELS / "resolution_categories.json"
DETECTOR_PATH = MODELS / "s_full.onnx"

WAREHOUSE_PATH = Path(
    os.environ.get(
        "WAREHOUSE_PATH", "C:/Users/Admin/Documents/personal project/data/warehouse/nyc311.duckdb"
    )
)

RDD_CONF = 0.07  # photo-level threshold chosen in the road damage detector project
SHORTLIST_K = 15
SHORTLISTER = "embedding"  # "tfidf" or "embedding": chosen on the dev set (eval/README.md)
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
MIN_PAIR_COUNT = 200
ACTIVE_SINCE = "2026-09-01"  # options must still be in use (data ends 2026-12-07)
DESC_MIN = 10
DESC_MAX = 1000
SESSION_LIMIT = 10

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.1-flash-lite")
GROQ_MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b")


def get_secret(name: str) -> str | None:
    """A secret from Streamlit secrets, else from the environment / .env. Never logged."""
    import streamlit as st
    from streamlit.errors import StreamlitSecretNotFoundError

    with contextlib.suppress(StreamlitSecretNotFoundError, FileNotFoundError):
        value = st.secrets.get(name)  # raises when there is no secrets.toml
        if value:
            return str(value).strip()
    load_dotenv(ROOT / ".env")
    value = os.environ.get(name, "").strip()
    return value or None
