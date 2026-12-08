"""Central configuration for the AqarVision Streamlit frontend."""
from __future__ import annotations

import os
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
ROOT_DIR = APP_DIR.parent

# Data / model locations (read-only from the frontend's point of view)
DATA_DIR = ROOT_DIR / "data" / "processed"
LISTINGS_CSV = DATA_DIR / "egypt_real_estate_listings_1000.csv"
BENCHMARKS_CSV = DATA_DIR / "compound_benchmarks_egp_per_sqm.csv"
CV_CLASSES_JSON = ROOT_DIR / "src" / "cv" / "classes.json"
CV_CHECKPOINT = ROOT_DIR / "models" / "cv_model.pth"
CSS_FILE = APP_DIR / "styles" / "theme.css"

# Backend connection (override with env var AQARVISION_API_URL or the sidebar field)
DEFAULT_BACKEND_URL = os.getenv("AQARVISION_API_URL", "http://127.0.0.1:8000").rstrip("/")

# Request timeouts in seconds (connect, read)
TIMEOUTS = {
    "health": (3, 5),
    "metadata": (3, 15),
    "predict": (3, 30),
    "chat": (3, 90),      # RAG retrieval + Gemini call can be slow on first request
    "image": (3, 90),     # first call loads the CV model
}

# Image upload rules (mirror api/main.py)
MAX_IMAGE_BYTES = 5 * 1024 * 1024
ALLOWED_IMAGE_EXT = {"jpg": "image/jpeg", "jpeg": "image/jpeg", "png": "image/png", "webp": "image/webp"}

# Brand palette (dark navy + cyan / violet / amber, same identity as the showcase page)
COLORS = {
    "cyan": "#22D3EE", "cyan_soft": "#67E8F9", "violet": "#A78BFA", "amber": "#FBBF24", "amber_soft": "#FDE68A",
    "rose": "#FB7185", "ink": "#EAF0FF", "muted": "#9AA8C7", "grid": "rgba(148,163,200,.14)",
}
CHART_SEQUENCE = [COLORS["cyan"], COLORS["amber"], COLORS["violet"], COLORS["cyan_soft"],
                  COLORS["rose"], COLORS["amber_soft"], "#A5B4FC"]
