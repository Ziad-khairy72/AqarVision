"""AqarVision Streamlit entry point.   Run from the repository root:

    streamlit run app/main.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

st.set_page_config(page_title="AqarVision", page_icon="🏡", layout="wide", initial_sidebar_state="expanded")

from app.components.ui import inject_css  # noqa: E402
from app.config import DEFAULT_BACKEND_URL  # noqa: E402
from app.pages import chatbot, dashboard, explorer, predictor, report, vision  # noqa: E402
from app.utils import state  # noqa: E402
from app.utils.i18n import t  # noqa: E402

st.session_state.setdefault("lang", "en")
st.session_state.setdefault("backend_url", DEFAULT_BACKEND_URL)

PAGES: dict = {}


def _dash(): inject_css(); dashboard.render(PAGES)
def _pred(): inject_css(); predictor.render(PAGES)
def _chat(): inject_css(); chatbot.render(PAGES)
def _vis(): inject_css(); vision.render(PAGES)
def _expl(): inject_css(); explorer.render(PAGES)
def _rep(): inject_css(); report.render(PAGES)


PAGES["dashboard"] = st.Page(_dash, title=t("nav_dashboard"), icon="📊", url_path="dashboard", default=True)
PAGES["predictor"] = st.Page(_pred, title=t("nav_predictor"), icon="💰", url_path="predictor")
PAGES["chat"] = st.Page(_chat, title=t("nav_chat"), icon="💬", url_path="assistant")
PAGES["vision"] = st.Page(_vis, title=t("nav_vision"), icon="🖼️", url_path="vision")
PAGES["explorer"] = st.Page(_expl, title=t("nav_explorer"), icon="🔎", url_path="explorer")
PAGES["report"] = st.Page(_rep, title=t("nav_report"), icon="📄", url_path="report")

nav = st.navigation(list(PAGES.values()))

with st.sidebar:
    st.markdown(f'<div class="sb-brand">Aqar<span>Vision</span></div><div class="sb-tag">{t("tagline")}</div>',
                unsafe_allow_html=True)
    lang_label = st.radio(t("language"), ["English", "العربية"], horizontal=True,
                          index=0 if st.session_state["lang"] == "en" else 1, key="lang_radio")
    new_lang = "en" if lang_label == "English" else "ar"
    if new_lang != st.session_state["lang"]:
        st.session_state["lang"] = new_lang
        st.rerun()

    st.text_input(t("backend_url"), key="backend_url")
    online, msg = state.health()
    cls, label = ("status-on", t("api_online")) if online else ("status-off", t("api_offline"))
    st.markdown(f'<span class="status-pill {cls}">● {label}</span>', unsafe_allow_html=True)
    if not online:
        st.caption(msg)
    if st.button(t("retry"), key="sb_retry"):
        state.clear_status_cache()
        st.rerun()

nav.run()
