import os
from dotenv import load_dotenv
import streamlit as st

load_dotenv()

try:
    GOOGLE_API_KEY = st.secrets["GOOGLE_API_KEY"]
except Exception:
    GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")


class Config:
    GOOGLE_API_KEY = GOOGLE_API_KEY

    CHROMA_PERSIST_DIR = os.getenv(
        "CHROMA_PERSIST_DIR",
        "./data/chroma_db"
    )
    CHROMA_COLLECTION_NAME = os.getenv(
    "CHROMA_COLLECTION_NAME",
    "research_papers"
)
    EMBEDDING_MODEL = os.getenv(
        "EMBEDDING_MODEL",
        "BAAI/bge-small-en-v1.5"
    )
    TEMPERATURE = float(
    os.getenv("TEMPERATURE", "0.2")
)

    GEMINI_MODEL = os.getenv(
        "GEMINI_MODEL",
        "gemini-2.0-flash"
    )
    
    # 500/100 measured best in eval/results.md (vs 1000 and 1500).
    CHUNK_SIZE = int(
        os.getenv("CHUNK_SIZE", "500")
    )

    CHUNK_OVERLAP = int(
        os.getenv("CHUNK_OVERLAP", "100")
    )
    MAX_OUTPUT_TOKENS = int(
    os.getenv("MAX_OUTPUT_TOKENS", "2048")
)
    # 8 x 500-char chunks keeps the LLM context close to the old 5 x 1000
    # while raising recall (hit@5 0.84 -> hit@10 0.92 in the evaluation).
    TOP_K_RESULTS = int(
        os.getenv("TOP_K_RESULTS", "8")
    )
    # "dense" (embeddings), "bm25" (keywords) or "hybrid" (both, fused with RRF).
    # See eval/results.md for the measured comparison behind the default.
    RETRIEVAL_MODE = os.getenv("RETRIEVAL_MODE", "hybrid")

    def validate(self):
        if not self.GOOGLE_API_KEY:
            raise ValueError(
                "GOOGLE_API_KEY is not set. Please add your Gemini API key."
            )


config = Config()