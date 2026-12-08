from __future__ import annotations

import re
import time
import uuid

import streamlit as st

from app.components.ui import empty_state, hero, K_BTN
from app.utils import state
from app.utils.i18n import SUGGESTED_QUESTIONS, get_lang, t

_FALLBACK_MARKERS = ("[نتائج البحث المباشر", "[تعذر الاتصال بـ Gemini")


def _typewriter(text: str):
    """Word-by-word reveal so answers feel live (the backend returns the full reply at once)."""
    for chunk in re.findall(r"\S+\s*|\s+", text):
        yield chunk
        time.sleep(0.012)


def _ensure():
    st.session_state.setdefault("chat_history", [])
    st.session_state.setdefault("chat_session_id", str(uuid.uuid4()))


def _ask(question: str) -> None:
    hist = st.session_state["chat_history"]
    hist.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner(t("thinking")):
            res = state.get_client().chat(question, st.session_state["chat_session_id"])
        if res.ok:
            reply = res.data.get("reply", "")
            # Backend returns the session id; keep it so every request uses the same one.
            st.session_state["chat_session_id"] = res.data.get("session_id", st.session_state["chat_session_id"])
            st.write_stream(_typewriter(reply))
            direct = any(m in reply for m in _FALLBACK_MARKERS)
            if direct:
                st.caption("ℹ️ Showing direct data results — the Gemini answer is unavailable (API key missing or call failed).")
            hist.append({"role": "assistant", "content": reply, "direct": direct})
        else:
            st.error(res.message)
            hist.append({"role": "assistant", "content": res.message, "error": True})


def render(nav_pages: dict) -> None:
    _ensure()
    hero(t("chat_title"), t("chat_sub"))
    top = st.columns([4, 1])
    top[0].caption(f"{t('session')}: `{st.session_state['chat_session_id'][:8]}…` · {t('chat_note')}")
    if top[1].button(t("clear_chat"), key="chat_clear"):
        st.session_state["chat_history"] = []
        st.session_state["chat_session_id"] = str(uuid.uuid4())
        st.rerun()

    pending = st.session_state.pop("chat_pending", None)

    if not st.session_state["chat_history"] and not pending:
        empty_state(t("chat_empty"), "💬")
        st.markdown(f"**{t('suggested')}**")
        qs = SUGGESTED_QUESTIONS.get(get_lang(), SUGGESTED_QUESTIONS["en"])
        cols = st.columns(2)
        for i, q in enumerate(qs):
            if cols[i % 2].button(q, key=f"chat_sugg_{i}", **K_BTN):
                st.session_state["chat_pending"] = q
                st.rerun()

    for m in st.session_state["chat_history"]:
        with st.chat_message(m["role"]):
            if m.get("error"):
                st.error(m["content"])
            else:
                st.markdown(m["content"])
                if m.get("direct"):
                    st.caption("ℹ️ Showing direct data results — the Gemini answer is unavailable.")

    if pending:
        _ask(pending)
    typed = st.chat_input(t("chat_placeholder"))
    if typed:
        _ask(typed)
