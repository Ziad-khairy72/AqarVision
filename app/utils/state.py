"""Streamlit session helpers: API client, cached metadata/health, cached datasets."""
from __future__ import annotations

import streamlit as st

from app.api_client import AqarVisionClient, ApiResult
from app.config import DEFAULT_BACKEND_URL
from app.utils import data as D


def backend_url() -> str:
    return st.session_state.get("backend_url", DEFAULT_BACKEND_URL).rstrip("/")


def get_client() -> AqarVisionClient:
    return AqarVisionClient(backend_url())


@st.cache_data(ttl=10, show_spinner=False)
def _health(url: str) -> tuple[bool, str]:
    r = AqarVisionClient(url).health()
    if r.ok and isinstance(r.data, dict) and r.data.get("status") == "healthy":
        return True, ""
    return False, r.message or "Unexpected health response."


def health() -> tuple[bool, str]:
    return _health(backend_url())


@st.cache_data(ttl=300, show_spinner=False)
def _metadata(url: str) -> tuple[dict | None, str]:
    r = AqarVisionClient(url).metadata()
    return (r.data, "") if r.ok else (None, r.message)


def metadata() -> tuple[dict | None, str]:
    return _metadata(backend_url())


def clear_status_cache() -> None:
    _health.clear()
    _metadata.clear()


@st.cache_data(show_spinner=False)
def listings():
    return D.load_listings()


@st.cache_data(show_spinner=False)
def benchmarks():
    return D.load_benchmarks()
