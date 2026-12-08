"""Small HTML/Streamlit UI helpers."""
from __future__ import annotations

import html

import inspect

import streamlit as st

from app.config import CSS_FILE, APP_DIR
from app.components.effects import background_effects
from app.utils.i18n import is_rtl, t


def inject_css() -> None:
    css = CSS_FILE.read_text(encoding="utf-8")
    if is_rtl():
        css += "\n" + (APP_DIR / "styles" / "rtl.css").read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)
    background_effects()


def hero(title: str, subtitle: str) -> None:
    st.markdown(f'<div class="hero"><h1>{html.escape(title)}</h1><p>{html.escape(subtitle)}</p></div>',
                unsafe_allow_html=True)


def kpi(label: str, value: str, sub: str = "", gold: bool = False) -> None:
    cls = "card kpi-gold" if gold else "card"
    sub_html = f'<div class="kpi-sub">{html.escape(sub)}</div>' if sub else ""
    st.markdown(f'<div class="{cls}"><div class="kpi-label">{html.escape(label)}</div>'
                f'<div class="kpi-value">{html.escape(value)}</div>{sub_html}</div>', unsafe_allow_html=True)


def empty_state(message: str, icon: str = "◌") -> None:
    st.markdown(f'<div class="empty"><div style="font-size:2rem">{icon}</div>{html.escape(message)}</div>',
                unsafe_allow_html=True)


def result_card(label: str, value: str, sub: str = "") -> None:
    sub_html = f'<div style="opacity:.8;margin-top:.2rem">{html.escape(sub)}</div>' if sub else ""
    st.markdown(f'<div class="result-main"><div class="lbl">{html.escape(label)}</div>'
                f'<div class="big">{html.escape(value)}</div>{sub_html}</div>', unsafe_allow_html=True)


def api_error(result, context: str = "") -> None:
    """Consistent error box for a failed ApiResult."""
    prefix = f"{context}: " if context else ""
    st.error(prefix + result.message)
    if result.detail and result.detail not in result.message:
        with st.expander("Technical details"):
            st.code(result.detail)


def _stretch(fn) -> dict:
    """Full-width kwargs that work on old (use_container_width) and new (width="stretch") Streamlit."""
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return {"use_container_width": True}
    return {"width": "stretch"} if "width" in params else {"use_container_width": True}


K_PLOT = _stretch(st.plotly_chart)
K_DF = _stretch(st.dataframe)
K_IMG = _stretch(st.image)
K_LINK = _stretch(st.page_link)
K_BTN = _stretch(st.button)
