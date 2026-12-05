from __future__ import annotations

import io
import json

import streamlit as st
from PIL import Image, UnidentifiedImageError

from app.components import charts
from app.components.ui import api_error, empty_state, hero, kpi, K_IMG, K_PLOT
from app.config import ALLOWED_IMAGE_EXT, CV_CLASSES_JSON, MAX_IMAGE_BYTES
from app.utils import state
from app.utils.i18n import t


def validate_upload(name: str, content: bytes) -> tuple[bool, str, str]:
    """Client-side checks mirroring api/main.py. Returns (ok, message, mime)."""
    ext = name.rsplit(".", 1)[-1].lower() if "." in name else ""
    if ext not in ALLOWED_IMAGE_EXT:
        return False, f"Unsupported file type “.{ext}”. Allowed: JPG, JPEG, PNG, WEBP.", ""
    if len(content) == 0:
        return False, "The file is empty.", ""
    if len(content) > MAX_IMAGE_BYTES:
        return False, f"File is {len(content) / 1024 / 1024:.1f} MB — the limit is 5 MB.", ""
    try:
        with Image.open(io.BytesIO(content)) as im:
            im.verify()
    except (UnidentifiedImageError, OSError, SyntaxError):
        return False, "This file is not a valid or readable image.", ""
    return True, "", ALLOWED_IMAGE_EXT[ext]


def _classes_hint() -> str:
    try:
        c = json.loads(CV_CLASSES_JSON.read_text(encoding="utf-8"))
        return ("Rooms: " + ", ".join(c["room_types"]) + " · Styles: " + ", ".join(c["styles"]))
    except Exception:
        return ""


def render(nav_pages: dict) -> None:
    hero(t("vision_title"), t("vision_sub"))
    hint = _classes_hint()
    if hint:
        st.caption(hint)
    up = st.file_uploader(t("upload"), type=list(ALLOWED_IMAGE_EXT), key="vis_upload")
    if up is None:
        empty_state(t("vision_empty"), "🖼️")
        return

    content = up.getvalue()
    ok, msg, mime = validate_upload(up.name, content)
    if not ok:
        st.error(msg)
        return

    left, right = st.columns([2, 3])
    with left:
        st.image(content, caption=f"{up.name} · {len(content) / 1024:.0f} KB", **K_IMG)
        go = st.button(t("analyze"), type="primary", key="vis_go")
    if go:
        with st.spinner(t("analyzing")):
            res = state.get_client().analyze_image(up.name, content, mime)
        if res.ok:
            st.session_state["vision_result"] = {"file": up.name, "size": len(content), "data": res.data}
        else:
            st.session_state.pop("vision_result", None)
            with right:
                api_error(res, "Image analysis failed")
                if res.status_code == 503:
                    st.info("The server could not find the trained CV checkpoint (models/cv_model.pth). "
                            "Place the trained file there and restart the backend.")
            return

    stored = st.session_state.get("vision_result")
    if not stored or stored["file"] != up.name or stored["size"] != len(content):
        return
    d = stored["data"]
    with right:
        k1, k2, k3 = st.columns(3)
        with k1:
            kpi(t("room_type"), d["room_type"].replace("_", " ").title(), f"{d['room_confidence']:.1%}", gold=True)
        with k2:
            kpi(t("style"), d["style"].replace("_", " ").title(), f"{d['style_confidence']:.1%}")
        with k3:
            kpi(t("confidence"), f"{d['confidence']:.1%}")
        if not d.get("is_confident", True):
            st.warning(t("low_conf"))
    p1, p2 = st.columns(2)
    p1.plotly_chart(charts.prob_bar(d["room_probs"], t("room_probs"), d["room_type"]), **K_PLOT)
    p2.plotly_chart(charts.prob_bar(d["style_probs"], t("style_probs"), d["style"]), **K_PLOT)
