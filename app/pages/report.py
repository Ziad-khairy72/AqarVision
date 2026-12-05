from __future__ import annotations

import streamlit as st

from app.components.ui import empty_state, hero, kpi
from app.utils import data as D
from app.utils import state
from app.utils.format import egp
from app.utils.i18n import t
from app.utils.pdf_report import build_report


def render(nav_pages: dict) -> None:
    hero(t("report_title"), t("report_sub"))
    last = st.session_state.get("last_prediction")
    if not last:
        empty_state(t("report_empty"), "📄")
        if st.button(t("nav_predictor"), key="rep_goto"):
            st.switch_page(nav_pages["predictor"])
        return

    inp, res = last["inputs"], last["result"]
    meta, _ = state.metadata()
    bench = D.find_benchmark(state.benchmarks(), inp["compound"]) if D.datasets_available()[0] else None

    c1, c2, c3 = st.columns(3)
    with c1:
        kpi(t("predicted_price"), egp(res["predicted_price_egp"]), f"{inp['type']} · {inp['city']}", gold=True)
    with c2:
        kpi(t("price_range"), egp(res["price_range_egp"]["min_egp"]), "to " + egp(res["price_range_egp"]["max_egp"]))
    with c3:
        kpi(t("price_sqm"), egp(res["price_per_sqm_egp"]), f"Estimate from {last['at']}")
    if bench is None:
        st.caption("No project benchmark matches this compound; the report will say so.")
    if meta is None:
        st.warning("Model metrics are unavailable (backend /metadata unreachable); the report will omit them.")

    name = st.text_input(t("client_name"), key="rep_name")
    ref = st.text_input(t("property_ref"), key="rep_ref")
    try:
        pdf = build_report(inputs=inp, result=res, model_meta=meta, benchmark=bench,
                           client_name=name.strip(), reference=ref.strip())
    except Exception as exc:  # report generation must never crash the page
        st.error(f"Could not generate the PDF: {exc}")
        return
    st.download_button(t("download_pdf"), pdf, "aqarvision_valuation_report.pdf", "application/pdf",
                       type="primary", key="rep_dl")
    st.caption(t("disclaimer_short"))
