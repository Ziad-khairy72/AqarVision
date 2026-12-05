from __future__ import annotations

from datetime import datetime

import streamlit as st

from app.components import charts
from app.components.ui import api_error, empty_state, hero, kpi, result_card, K_PLOT
from app.utils import data as D
from app.utils import state
from app.utils.payload import build_predict_payload
from app.utils.format import egp, egp_short
from app.utils.i18n import t


def _select(label, options, key):
    """selectbox that resets safely when the options list changes."""
    if st.session_state.get(key) not in options:
        st.session_state.pop(key, None)
    return st.selectbox(label, options, key=key)


def render(nav_pages: dict) -> None:
    hero(t("predict_title"), t("predict_sub"))
    meta, err = state.metadata()
    if meta is None:
        st.error(f"Could not load /metadata — the form cannot be built. {err}")
        if st.button(t("retry"), key="pred_retry"):
            state.clear_status_cache()
            st.rerun()
        return

    # Dependent dropdowns must live OUTSIDE st.form so they can re-run on change.
    with st.container(border=True):
        a, b = st.columns(2)
        with a:
            ptype = _select(t("type"), meta["types"], "pr_type")
            gov = _select(t("governorate"), meta["governorates"], "pr_gov")
            cities = meta["cities_by_governorate"].get(gov, [])
            city = _select(t("city"), cities, "pr_city")
        with b:
            districts = meta["districts_by_city"].get(city, [])
            compounds = meta["compounds_by_city"].get(city, [])
            district = _select(t("district"), districts, f"pr_dist_{city}")
            compound = _select(t("compound"), compounds, f"pr_comp_{city}")
            finishing = _select(t("finishing"), meta["finishing_options"], "pr_fin")

        c1, c2, c3, c4 = st.columns(4)
        size = c1.number_input(t("area"), min_value=1.0, max_value=100000.0, value=160.0, step=5.0, key="pr_size")
        beds = c2.number_input(t("bedrooms"), min_value=0, max_value=50, value=3, step=1, key="pr_beds")
        baths = c3.number_input(t("bathrooms"), min_value=0, max_value=50, value=2, step=1, key="pr_baths")
        pay = c4.selectbox(t("payment"), meta["payment_methods"],
                           index=meta["payment_methods"].index("Installments") if "Installments" in meta["payment_methods"] else 0,
                           key="pr_pay")
        f1, f2, f3, f4 = st.columns(4)
        maid = f1.checkbox(t("maid_room"), key="pr_maid")
        pool = f2.checkbox(t("pool"), key="pr_pool")
        garden = f3.checkbox(t("garden"), key="pr_garden")
        sea = f4.checkbox(t("sea_view"), key="pr_sea")
        go = st.button(t("predict_btn"), type="primary", key="pr_go")

    if go:
        # Exact PropertyInput schema from api/main.py (booleans stay booleans; backend converts to 0/1)
        payload = build_predict_payload(
            ptype=ptype, governorate=gov, city=city, district=district, compound=compound, size_sqm=size,
            bedrooms=beds, bathrooms=baths, maid=maid, finishing=finishing, pool=pool, garden=garden,
            sea_view=sea, payment=pay)
        with st.spinner(t("predicting")):
            res = state.get_client().predict(payload)
        if res.ok:
            st.session_state["last_prediction"] = {"inputs": payload, "result": res.data,
                                                   "at": datetime.now().isoformat(timespec="seconds")}
            st.toast("Estimate ready", icon="✅")
        else:
            api_error(res, "Prediction failed")

    last = st.session_state.get("last_prediction")
    if not last:
        empty_state(t("no_prediction"), "🏠")
        return

    r, inp = last["result"], last["inputs"]
    st.divider()
    left, right = st.columns([3, 2])
    with left:
        result_card(t("predicted_price"), egp(r["predicted_price_egp"]), f"{inp['type']} · {inp['city']} · {inp['size_sqm']:,.0f} m²")
    with right:
        kpi(t("price_sqm"), egp(r["price_per_sqm_egp"]), f"{t('model_used')}: {r.get('model_used') or '—'}", gold=True)
    m1, m2 = st.columns(2)
    with m1:
        kpi(t("min_price"), egp_short(r["price_range_egp"]["min_egp"]), egp(r["price_range_egp"]["min_egp"]))
    with m2:
        kpi(t("max_price"), egp_short(r["price_range_egp"]["max_egp"]), egp(r["price_range_egp"]["max_egp"]))
    st.plotly_chart(charts.price_range_chart(r["price_range_egp"]["min_egp"], r["predicted_price_egp"],
                                             r["price_range_egp"]["max_egp"]), **K_PLOT)
    st.caption(t("range_note") + f" (×{meta.get('range_ratio_low')} – ×{meta.get('range_ratio_high')})")

    bm = D.find_benchmark(state.benchmarks(), inp["compound"])
    if bm:
        st.markdown(f"**Benchmark — {bm['compoundName']}** · {int(bm['listingCount'])} listings · "
                    f"median {egp(bm['medianPricePerSqmEgp'])}/m² · your estimate {egp(r['price_per_sqm_egp'])}/m²")
    else:
        st.caption("No compound benchmark in the project dataset matches this selection.")
    if st.button(t("go_report"), key="pr_report"):
        st.switch_page(nav_pages["report"])
