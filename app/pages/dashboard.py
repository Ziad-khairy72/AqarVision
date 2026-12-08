from __future__ import annotations

import streamlit as st

from app.components import charts
from app.config import COLORS
from app.components.ui import empty_state, hero, kpi, K_LINK, K_PLOT
from app.utils import data as D
from app.utils import state
from app.utils.format import egp_short, num
from app.utils.i18n import t


def render(nav_pages: dict) -> None:
    hero(t("welcome"), t("welcome_sub"))

    ok_data, err = D.datasets_available()
    if not ok_data:
        st.error(err)
        return
    L, B = state.listings(), state.benchmarks()
    S = D.dataset_summary(L, B)

    st.subheader(t("system_status"))
    online, msg = state.health()
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        kpi("Backend API", t("api_online") if online else t("api_offline"), state.backend_url(), gold=True)
    with c2:
        kpi(t("listings"), num(S["n_listings"]), f"{S['n_cities']} {t('cities').lower()}")
    with c3:
        kpi(t("compound_benchmarks"), num(S["n_compound_benchmarks"]),
            f"+ {S['n_city_benchmarks']} {t('city_benchmarks').lower()}")
    with c4:
        kpi("Developers in listings", num(S["n_developers"]))
    if not online:
        st.warning(msg)

    st.subheader(t("market_insights"))
    k1, k2, k3 = st.columns(3)
    with k1:
        kpi(t("median_price"), egp_short(S["median_price_egp"]), f"{S['n_with_price']} listings with a price")
    with k2:
        kpi(t("median_ppsqm"), egp_short(S["median_ppsqm_egp"]), f"{S['n_with_ppsqm']} listings with price/m²")
    with k3:
        kpi("Median area", f"{num(S['median_area_sqm'])} m²")

    cs = D.city_stats(L)
    a, b = st.columns(2)
    with a:
        st.plotly_chart(charts.hbar(cs.head(12), "listings", "city", t("listings_by_city"), "Listings"),
                        **K_PLOT)
    with b:
        top = cs.dropna(subset=["median_ppsqm_egp"]).sort_values("median_ppsqm_egp", ascending=False).head(12)
        st.plotly_chart(charts.hbar(top, "median_ppsqm_egp", "city", t("median_ppsqm_by_city"), "EGP / m²",
                                    color=COLORS["amber"]), **K_PLOT)
    c, d = st.columns(2)
    with c:
        tiers = L["dealTier"].value_counts().rename_axis("tier").reset_index(name="count")
        st.plotly_chart(charts.donut(tiers, "tier", "count", t("deal_tiers")), **K_PLOT)
    with d:
        comp = B[(B["compoundName"] != D.GENERAL_BENCHMARK_LABEL) & (B["listingCount"] >= 5)]
        comp = comp.sort_values("medianPricePerSqmEgp", ascending=False).head(10)
        if comp.empty:
            empty_state("No compound benchmarks with ≥ 5 listings.")
        else:
            st.plotly_chart(charts.hbar(comp, "medianPricePerSqmEgp", "compoundName",
                                        t("top_compounds") + " (≥ 5 listings)", "EGP / m²"),
                            **K_PLOT)

    st.subheader(t("quick_access"))
    cols = st.columns(5)
    for col, key in zip(cols, ["predictor", "chat", "vision", "explorer", "report"]):
        with col:
            st.page_link(nav_pages[key], label=t(f"nav_{key}"), **K_LINK)
