"""Dataset loading and aggregation. Uses only columns that exist in the project CSVs."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from app.config import BENCHMARKS_CSV, LISTINGS_CSV

GENERAL_BENCHMARK_LABEL = "(General City Benchmark)"

_PAYMENT_MAP = {
    "Cash": "Cash",
    "Installments": "Installments",
    "Installment": "Installments",
    "Cash or Installments": "Cash or Installments",
    "Cash or Installment": "Cash or Installments",
}


@lru_cache(maxsize=1)
def _load_listings_cached() -> pd.DataFrame:
    df = pd.read_csv(LISTINGS_CSV)
    # Derived display column only; the original paymentMethod column is left untouched.
    df["paymentGroup"] = df["paymentMethod"].map(_PAYMENT_MAP)
    return df


@lru_cache(maxsize=1)
def _load_benchmarks_cached() -> pd.DataFrame:
    return pd.read_csv(BENCHMARKS_CSV)


def load_listings() -> pd.DataFrame:
    return _load_listings_cached().copy()


def load_benchmarks() -> pd.DataFrame:
    return _load_benchmarks_cached().copy()


def datasets_available() -> tuple[bool, str]:
    missing = [p.name for p in (LISTINGS_CSV, BENCHMARKS_CSV) if not p.exists()]
    if missing:
        return False, "Missing dataset file(s): " + ", ".join(missing)
    return True, ""


def _med(s: pd.Series):
    s = s.dropna()
    return float(s.median()) if len(s) else None


def dataset_summary(listings: pd.DataFrame, bench: pd.DataFrame) -> dict:
    compound_rows = bench[bench["compoundName"] != GENERAL_BENCHMARK_LABEL]
    return {
        "n_listings": int(len(listings)),
        "n_benchmark_rows": int(len(bench)),
        "n_compound_benchmarks": int(len(compound_rows)),
        "n_city_benchmarks": int(len(bench) - len(compound_rows)),
        "n_cities": int(listings["city"].nunique()),
        "n_developers": int(listings["developerName"].nunique()),
        "median_price_egp": _med(listings["priceEgp"]),
        "median_ppsqm_egp": _med(listings["pricePerSqmEgp"]),
        "median_area_sqm": _med(listings["areaSqm"]),
        "n_with_price": int(listings["priceEgp"].notna().sum()),
        "n_with_ppsqm": int(listings["pricePerSqmEgp"].notna().sum()),
    }


def city_stats(listings: pd.DataFrame) -> pd.DataFrame:
    g = listings.groupby("city")
    out = pd.DataFrame({
        "listings": g.size(),
        "median_price_egp": g["priceEgp"].median(),
        "median_ppsqm_egp": g["pricePerSqmEgp"].median(),
        "median_area_sqm": g["areaSqm"].median(),
    }).reset_index()
    return out.sort_values("listings", ascending=False).reset_index(drop=True)


def type_stats(listings: pd.DataFrame) -> pd.DataFrame:
    d = listings.dropna(subset=["propertyType"])
    g = d.groupby("propertyType")
    out = pd.DataFrame({
        "listings": g.size(),
        "median_price_egp": g["priceEgp"].median(),
        "median_ppsqm_egp": g["pricePerSqmEgp"].median(),
        "median_area_sqm": g["areaSqm"].median(),
    }).reset_index()
    return out.sort_values("listings", ascending=False).reset_index(drop=True)


def developer_stats(listings: pd.DataFrame, min_listings: int = 1) -> pd.DataFrame:
    d = listings.dropna(subset=["developerName"])
    g = d.groupby("developerName")
    out = pd.DataFrame({
        "listings": g.size(),
        "compounds": g["compoundName"].nunique(),
        "cities": g["city"].nunique(),
        "median_price_egp": g["priceEgp"].median(),
        "median_ppsqm_egp": g["pricePerSqmEgp"].median(),
        "median_down_payment_pct": g["downPaymentPercent"].median(),
        "median_installment_years": g["installmentYears"].median(),
    }).reset_index()
    out = out[out["listings"] >= min_listings]
    return out.sort_values("listings", ascending=False).reset_index(drop=True)


def payment_summary(listings: pd.DataFrame) -> pd.DataFrame:
    g = listings.dropna(subset=["paymentGroup"]).groupby("paymentGroup")
    return pd.DataFrame({
        "listings": g.size(),
        "median_price_egp": g["priceEgp"].median(),
        "median_ppsqm_egp": g["pricePerSqmEgp"].median(),
    }).reset_index()


def installment_by_city(listings: pd.DataFrame, min_rows: int = 5) -> pd.DataFrame:
    d = listings.dropna(subset=["installmentYears"])
    g = d.groupby("city")
    out = pd.DataFrame({
        "plans": g.size(),
        "median_down_payment_pct": g["downPaymentPercent"].median(),
        "median_installment_years": g["installmentYears"].median(),
        "median_monthly_installment_egp": g["monthlyInstallmentEgp"].median(),
    }).reset_index()
    return out[out["plans"] >= min_rows].sort_values("plans", ascending=False).reset_index(drop=True)


def filter_listings(df: pd.DataFrame, *, text: str = "", cities=None, types=None,
                    price_range=None, bedrooms=None, payment=None, completion=None) -> pd.DataFrame:
    out = df
    if text:
        t = text.strip().lower()
        cols = ["title", "compoundName", "developerName", "district", "address"]
        mask = np.zeros(len(out), dtype=bool)
        for c in cols:
            mask |= out[c].fillna("").astype(str).str.lower().str.contains(t, regex=False).to_numpy()
        out = out[mask]
    if cities:
        out = out[out["city"].isin(cities)]
    if types:
        out = out[out["propertyType"].isin(types)]
    if price_range:
        lo, hi = price_range
        out = out[out["priceEgp"].between(lo, hi)]  # rows with missing price are excluded when range is narrowed
    if bedrooms:
        out = out[out["bedrooms"].isin(bedrooms)]
    if payment:
        out = out[out["paymentGroup"].isin(payment)]
    if completion:
        out = out[out["completionStatus"].isin(completion)]
    return out


def find_benchmark(bench: pd.DataFrame, compound: str | None, city_hints: list[str] | None = None) -> dict | None:
    """Return the benchmark row for a compound (case-insensitive exact match) or None.

    The model metadata and the benchmark CSV use different city naming, so matching is by
    compound name only; if nothing matches, no benchmark is claimed.
    """
    if not compound or compound.strip().lower() == "non-compound":
        return None
    m = bench[bench["compoundName"].str.strip().str.lower() == compound.strip().lower()]
    if m.empty:
        return None
    return m.sort_values("listingCount", ascending=False).iloc[0].to_dict()
