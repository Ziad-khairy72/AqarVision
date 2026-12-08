from __future__ import annotations

import streamlit as st

from app.components import charts
from app.config import COLORS
from app.components.ui import empty_state, hero, kpi, K_DF, K_PLOT
from app.utils import data as D
from app.utils import state
from app.utils.format import egp_short, num
from app.utils.i18n import t

TABLE_COLS = ["title", "propertyType", "city", "district", "compoundName", "developerName", "priceEgp",
              "pricePerSqmEgp", "areaSqm", "bedrooms", "bathrooms", "paymentGroup", "downPaymentPercent",
              "installmentYears", "completionStatus", "dealTier", "url"]


def _filters(L):
    with st.expander("Filters", expanded=True):
        text = st.text_input(t("search"), key="ex_text")
        c1, c2, c3 = st.columns(3)
        cities = c1.multiselect("City", sorted(L["city"].dropna().unique()), key="ex_city")
        types = c2.multiselect("Property type", sorted(L["propertyType"].dropna().unique()), key="ex_type")
        pay = c3.multiselect("Payment", sorted(L["paymentGroup"].dropna().unique()), key="ex_pay")
        d1, d2, d3 = st.columns(3)
        pmin, pmax = float(L["priceEgp"].min()), float(L["priceEgp"].max())
        use_price = d1.checkbox("Filter by price (EGP)", key="ex_use_price")
        price = d1.slider("Price range", pmin, pmax, (pmin, pmax), step=100000.0, key="ex_price",
                          disabled=not use_price, format="%.0f")
        beds = d2.multiselect("Bedrooms", sorted(L["bedrooms"].dropna().unique().astype(int)), key="ex_beds")
        comp = d3.multiselect("Completion", sorted(L["completionStatus"].dropna().unique()), key="ex_comp")
    return D.filter_listings(L, text=text, cities=cities, types=types, price_range=price if use_price else None,
                             bedrooms=beds, payment=pay, completion=comp)


def render(nav_pages: dict) -> None:
    hero(t("explorer_title"), t("explorer_sub"))
    ok, err = D.datasets_available()
    if not ok:
        st.error(err)
        return
    L, B = state.listings(), state.benchmarks()
    F = _filters(L)
    st.caption(f"{len(F):,} of {len(L):,} listings match.")
    if F.empty:
        empty_state(t("no_results"), "🔍")
        return

    tabs = st.tabs([t("tab_listings"), t("tab_cities"), t("tab_types"), t("tab_prices"),
                    t("tab_compounds"), t("tab_payment")])

    with tabs[0]:
        cols = [c for c in TABLE_COLS if c in F.columns]
        st.dataframe(
            F[cols], **K_DF, hide_index=True, height=480,
            column_config={
                "priceEgp": st.column_config.NumberColumn("Price (EGP)", format="localized"),
                "pricePerSqmEgp": st.column_config.NumberColumn("EGP / m²", format="localized"),
                "areaSqm": st.column_config.NumberColumn("Area (m²)", format="%.0f"),
                "downPaymentPercent": st.column_config.NumberColumn("Down pay %", format="%.1f"),
                "url": st.column_config.LinkColumn("Link"),
            })
        st.download_button("Download filtered listings (CSV)", F.to_csv(index=False).encode("utf-8-sig"),
                           "aqarvision_listings_filtered.csv", "text/csv", key="ex_dl")

    with tabs[1]:
        cs = D.city_stats(F)
        a, b = st.columns(2)
        a.plotly_chart(charts.hbar(cs.head(15), "listings", "city", t("listings_by_city"), "Listings"), **K_PLOT)
        top = cs.dropna(subset=["median_ppsqm_egp"]).sort_values("median_ppsqm_egp", ascending=False).head(15)
        b.plotly_chart(charts.hbar(top, "median_ppsqm_egp", "city", t("median_ppsqm_by_city"), "EGP / m²", color=COLORS["amber"]),
                       **K_PLOT)
        st.dataframe(cs, **K_DF, hide_index=True)

    with tabs[2]:
        ts = D.type_stats(F)
        a, b = st.columns(2)
        a.plotly_chart(charts.hbar(ts, "listings", "propertyType", "Listings by property type", "Listings"), **K_PLOT)
        tp = ts.dropna(subset=["median_ppsqm_egp"])
        b.plotly_chart(charts.hbar(tp, "median_ppsqm_egp", "propertyType", "Median price per m² by type", "EGP / m²", color=COLORS["amber"]),
                       **K_PLOT)
        st.dataframe(ts, **K_DF, hide_index=True)

    with tabs[3]:
        st.caption("Log scale is recommended: a few very large listings stretch the linear axis.")
        log = st.toggle("Log scale", value=True, key="ex_log")
        a, b = st.columns(2)
        a.plotly_chart(charts.histogram(F, "priceEgp", "Listing price distribution", "Price (EGP)", log), **K_PLOT)
        b.plotly_chart(charts.histogram(F, "pricePerSqmEgp", "Price per m² distribution", "EGP / m²", log), **K_PLOT)
        top_cities = F["city"].value_counts().head(10).index
        st.plotly_chart(charts.box(F[F["city"].isin(top_cities)], "city", "pricePerSqmEgp",
                                   "Price per m² by city (top 10 by listings)", "EGP / m²", log), **K_PLOT)

    with tabs[4]:
        st.markdown("**Compound benchmarks** (`compound_benchmarks_egp_per_sqm.csv`)")
        c1, c2 = st.columns(2)
        bcities = c1.multiselect("Benchmark city", sorted(B["city"].dropna().unique()), key="ex_bcity")
        min_n = c2.slider("Min. listings behind benchmark", 1, int(B["listingCount"].max()), 3, key="ex_minn")
        BB = B[B["compoundName"] != D.GENERAL_BENCHMARK_LABEL]
        BB = BB[BB["listingCount"] >= min_n]
        if bcities:
            BB = BB[BB["city"].isin(bcities)]
        if BB.empty:
            empty_state("No benchmarks match these filters.")
        else:
            sel = BB.sort_values("medianPricePerSqmEgp", ascending=False).head(20)
            st.plotly_chart(charts.hbar(sel, "medianPricePerSqmEgp", "compoundName",
                                        "Median price per m² — top 20 compounds", "EGP / m²"), **K_PLOT)
            st.dataframe(BB.sort_values("medianPricePerSqmEgp", ascending=False), **K_DF, hide_index=True,
                         column_config={"medianPricePerSqmEgp": st.column_config.NumberColumn(format="localized"),
                                        "avgPricePerSqmEgp": st.column_config.NumberColumn(format="localized"),
                                        "medianUnitPriceEgp": st.column_config.NumberColumn(format="localized")})
        st.markdown("**Developers** (from the filtered listings)")
        dv = D.developer_stats(F, min_listings=2)
        if dv.empty:
            empty_state("No developer has ≥ 2 listings in the current filter.")
        else:
            st.dataframe(dv, **K_DF, hide_index=True,
                         column_config={"median_price_egp": st.column_config.NumberColumn(format="localized"),
                                        "median_ppsqm_egp": st.column_config.NumberColumn(format="localized")})
        cmp_ = F.dropna(subset=["pricePerSqmEgp", "areaSqm"])
        if not cmp_.empty:
            st.plotly_chart(charts.scatter(cmp_, "areaSqm", "priceEgp", "city", "Area vs. price (log-log)",
                                           ["title", "compoundName"]), **K_PLOT)

    with tabs[5]:
        ps = D.payment_summary(F)
        n_with_plan = int(F["installmentYears"].notna().sum())
        k = st.columns(3)
        with k[0]:
            kpi("Listings with a payment method", num(int(F["paymentGroup"].notna().sum())))
        with k[1]:
            kpi("Listings with installment years", num(n_with_plan))
        with k[2]:
            kpi("Median down payment", f"{F['downPaymentPercent'].median():.1f}%" if F["downPaymentPercent"].notna().any() else "—")
        a, b = st.columns(2)
        if not ps.empty:
            a.plotly_chart(charts.donut(ps, "paymentGroup", "listings", "Payment method mix"), **K_PLOT)
        if F["installmentYears"].notna().any():
            b.plotly_chart(charts.histogram(F, "installmentYears", "Installment years", "Years", nbins=20), **K_PLOT)
        ib = D.installment_by_city(F)
        if ib.empty:
            st.caption("Not enough installment data per city (≥ 5 plans) for a city comparison.")
        else:
            st.markdown("**Installment plans by city** (cities with ≥ 5 plans)")
            st.dataframe(ib, **K_DF, hide_index=True,
                         column_config={"median_monthly_installment_egp": st.column_config.NumberColumn(format="localized")})
        st.caption("Raw 'Installment' / 'Installments' values are merged into one group for display; source data is unchanged. "
                   "Many listings have no payment-plan fields, so these figures cover only listings that include them.")
