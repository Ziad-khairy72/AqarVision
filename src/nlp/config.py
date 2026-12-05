import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parents[2]
load_dotenv(BASE_DIR / ".env")

DATA_DIR = BASE_DIR / "data" / "processed"
LISTINGS_CSV = DATA_DIR / "egypt_real_estate_listings_1000.csv"
BENCHMARKS_CSV = DATA_DIR / "compound_benchmarks_egp_per_sqm.csv"
CHROMA_DIR = BASE_DIR / "chroma_db"

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL_ID = "gemini-3.5-flash-lite"
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"