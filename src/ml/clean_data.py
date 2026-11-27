import re
from pathlib import Path
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]
RAW_PATH = BASE_DIR / "data" / "raw" / "egypt_real_estate_listings.csv"
PROCESSED_PATH = BASE_DIR / "data" / "processed" / "cleaned_listings.csv"

# Phrases that contain "furnished" but mean something else (removed before classification)
NOT_FURNISHED_PATTERN = (
    r"semi[\s\-]?furnished|un[\s\-]?furnished|not\s+furnished|"
    r"غير مفروش|نصف مفروش|شبه مفروش"
)


def extract_finishing(text: str) -> str:
    t = str(text).lower()
    t = re.sub(NOT_FURNISHED_PATTERN, " ", t)

    if re.search(r"\b(core\s*&?\s*shell|core\s+and\s+shell|unfinished|red\s+brick)\b", t) or "بدون تشطيب" in t:
        return "Core & Shell"
    if re.search(r"\bsemi[\s\-]?finished\b", t) or "نصف تشطيب" in t:
        return "Semi Finished"
    if re.search(r"\bfurnished\b", t) or "مفروش" in t:
        return "Furnished"
    if re.search(r"\b(fully\s+finished|super\s+lux|ultra\s+lux)\b", t) or any(
        k in t for k in ["تشطيب كامل", "سوبر لوكس"]
    ):
        return "Fully Finished"
    return "Not Specified"


def split_location(loc: str) -> pd.Series:
    """Expected format: Compound, District, City, Governorate (compound first, governorate last)."""
    if pd.isna(loc) or not str(loc).strip():
        return pd.Series(["Unknown", "Unknown", "Unknown", "Non-Compound"])
    parts = [p.strip() for p in str(loc).split(",") if p.strip()]
    governorate = parts[-1] if len(parts) >= 1 else "Unknown"
    city = parts[-2] if len(parts) >= 2 else governorate
    district = parts[-3] if len(parts) >= 4 else city
    compound = parts[0] if len(parts) >= 3 else "Non-Compound"
    return pd.Series([governorate, city, district, compound])


def clean_dataset() -> None:
    print("Loading raw dataset...")
    df = pd.read_csv(RAW_PATH)
    initial_rows = len(df)

    # Diagnostic: check that the location format matches split_location's assumption
    print("\nLocation parts distribution (number of commas + 1):")
    print((df["location"].astype(str).str.count(",") + 1).value_counts().sort_index().to_string())
    print()

    # 1. Remove exact duplicate URLs
    df = df.drop_duplicates(subset=["url"]).copy()
    after_url_dedup = len(df)
    print(f"Removed {initial_rows - after_url_dedup} duplicate URLs.")

    # 2. Clean target (price), including any 'EGP' prefix/suffix
    df["price"] = (
        df["price"]
        .astype(str)
        .str.replace("EGP", "", case=False, regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
    )
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    before_price_drop = len(df)
    df = df.dropna(subset=["price"]).copy()
    print(f"Removed {before_price_drop - len(df)} rows with missing/invalid price.")

    # 3. Clean down_payment
    df["down_payment"] = (
        df["down_payment"]
        .astype(str)
        .str.replace("EGP", "", case=False, regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
    )
    df["down_payment"] = pd.to_numeric(df["down_payment"], errors="coerce").fillna(0.0)

    # 4. Clean property type
    df["type"] = df["type"].fillna("Unknown").astype(str).str.strip()

    # 5. Extract area in sqm and drop rows without area (avoid distorting the main feature)
    size_sqm = df["size"].astype(str).str.extract(r"([\d,\.]+)\s*sqm", expand=False)
    df["size_sqm"] = pd.to_numeric(size_sqm.str.replace(",", "", regex=False), errors="coerce")
    before_size_drop = len(df)
    df = df.dropna(subset=["size_sqm"]).copy()
    print(f"Removed {before_size_drop - len(df)} rows with missing size_sqm.")

    # 6. Extract bedrooms_num and has_maid_room (NaNs are imputed inside the model Pipeline)
    bed_str = df["bedrooms"].astype(str)
    df["has_maid_room"] = bed_str.str.contains("maid", case=False, na=False).astype(int)
    bed_num = (
        bed_str.str.replace("studio", "0", case=False, regex=False)
        .str.extract(r"(\d+)", expand=False)
    )
    df["bedrooms_num"] = pd.to_numeric(bed_num, errors="coerce")

    # 7. Extract bathrooms_num (NaNs are imputed inside the model Pipeline)
    bath_num = df["bathrooms"].astype(str).str.extract(r"(\d+)", expand=False)
    df["bathrooms_num"] = pd.to_numeric(bath_num, errors="coerce")

    # 8. Clean payment_method
    df["payment_method"] = np.where(
        df["payment_method"].isna(),
        np.where(df["down_payment"] > 0, "Installments", "Cash"),
        df["payment_method"],
    )

    # 9. Split location into governorate, city, district, compound
    df[["governorate", "city", "district", "compound"]] = df["location"].apply(split_location)

    # 10. Extract finishing and amenities from description
    desc = df["description"].fillna("").astype(str)
    df["finishing"] = desc.apply(extract_finishing)
    df["has_pool"] = desc.str.contains(r"\bpools?\b|حمام سباحة|حمامات سباحة", case=False, regex=True).astype(int)
    df["has_garden"] = desc.str.contains(r"\bgardens?\b|حديقة|حدائق", case=False, regex=True).astype(int)
    df["sea_view"] = desc.str.contains(
        r"\b(sea\s+view|view\s+on\s+sea|direct\s+sea|lagoon\s+view)\b|إطلالة على البحر|فيو بحر",
        case=False,
        regex=True,
    ).astype(int)

    # 11. Parse available_from date
    avail_dt = pd.to_datetime(df["available_from"], errors="coerce")
    df["available_year"] = avail_dt.dt.year.fillna(2025).astype(int)
    df["available_month"] = avail_dt.dt.month.fillna(9).astype(int)

    # 12. Filter unrealistic scraping outliers
    # NOTE: this filter uses price_per_sqm, so reported metrics are for the filtered dataset only
    df["price_per_sqm"] = df["price"] / df["size_sqm"]
    before_outlier_drop = len(df)
    df = df[
        (df["price"] >= 200_000)
        & (df["price"] <= 400_000_000)
        & (df["size_sqm"] >= 25)
        & (df["size_sqm"] <= 5_000)
        & (df["price_per_sqm"] >= 2_000)
        & (df["price_per_sqm"] <= 350_000)
    ].copy()
    print(f"Removed {before_outlier_drop - len(df)} outlier rows.")

    # 13. Deduplicate identical listings posted under different URLs (prevents train/test leakage)
    # NOTE: this may also drop genuinely identical units in the same compound; acceptable trade-off
    dedup_subset = [
        "type",
        "governorate",
        "city",
        "district",
        "compound",
        "size_sqm",
        "bedrooms_num",
        "bathrooms_num",
        "finishing",
        "price",
    ]
    before_prop_dedup = len(df)
    df = df.drop_duplicates(subset=dedup_subset).copy()
    print(f"Removed {before_prop_dedup - len(df)} duplicate property listings (different URLs).")

    final_cols = [
        "type",
        "governorate",
        "city",
        "district",
        "compound",
        "size_sqm",
        "bedrooms_num",
        "bathrooms_num",
        "has_maid_room",
        "finishing",
        "has_pool",
        "has_garden",
        "sea_view",
        "payment_method",
        "down_payment",
        "available_year",
        "available_month",
        "price",
    ]
    cleaned_df = df[final_cols].reset_index(drop=True)

    PROCESSED_PATH.parent.mkdir(parents=True, exist_ok=True)
    cleaned_df.to_csv(PROCESSED_PATH, index=False)

    print("\n=== Cleaning Completed Successfully ===")
    print(f"Initial rows : {initial_rows}")
    print(f"Cleaned rows : {len(cleaned_df)} (Total removed: {initial_rows - len(cleaned_df)})")
    print(f"Saved to     : {PROCESSED_PATH}")
    print("\nFinishing distribution:")
    print(cleaned_df["finishing"].value_counts().to_string())


if __name__ == "__main__":
    clean_dataset()