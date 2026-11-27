from pathlib import Path
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]
RAW_PATH = BASE_DIR / "data" / "raw" / "egypt_real_estate_listings.csv"
PROCESSED_PATH = BASE_DIR / "data" / "processed" / "cleaned_listings.csv"


def extract_finishing(text: str) -> str:
    t = str(text).lower()
    if any(k in t for k in ["core & shell", "core and shell", "unfinished", "red brick", "بدون تشطيب"]):
        return "Core & Shell"
    if any(k in t for k in ["semi finished", "semi-finished", "نصف تشطيب"]):
        return "Semi Finished"
    if any(k in t for k in ["furnished", "مفروش"]):
        return "Furnished"
    if any(k in t for k in ["fully finished", "super lux", "ultra lux", "تشطيب كامل", "سوبر لوكس"]):
        return "Fully Finished"
    return "Not Specified"


def split_location(loc: str) -> pd.Series:
    if pd.isna(loc) or not str(loc).strip():
        return pd.Series(["Unknown", "Unknown", "Non-Compound"])
    parts = [p.strip() for p in str(loc).split(",") if p.strip()]
    governorate = parts[-1] if len(parts) >= 1 else "Unknown"
    city = parts[-2] if len(parts) >= 2 else governorate
    compound = parts[0] if len(parts) >= 3 else "Non-Compound"
    return pd.Series([governorate, city, compound])


def clean_dataset() -> None:
    print("Loading raw dataset...")
    df = pd.read_csv(RAW_PATH)
    initial_rows = len(df)

    # 1. Remove duplicate URLs
    df = df.drop_duplicates(subset=["url"]).copy()

    # 2. Clean Target (price) and drop missing prices
    df["price"] = (
        df["price"]
        .astype(str)
        .str.replace(",", "", regex=False)
        .str.strip()
    )
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df = df.dropna(subset=["price"]).copy()

    # 3. Clean down_payment (remove 'EGP' and commas, fill NaN with 0)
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

    # 5. Extract area in sqm from '1,507 sqft / 140 sqm'
    size_sqm = df["size"].astype(str).str.extract(r"([\d,\.]+)\s*sqm", expand=False)
    df["size_sqm"] = pd.to_numeric(size_sqm.str.replace(",", "", regex=False), errors="coerce")
    df["size_sqm"] = df["size_sqm"].fillna(df.groupby("type")["size_sqm"].transform("median"))
    df["size_sqm"] = df["size_sqm"].fillna(df["size_sqm"].median())

    # 6. Extract bedrooms_num and has_maid_room
    bed_str = df["bedrooms"].astype(str)
    df["has_maid_room"] = bed_str.str.contains("maid", case=False, na=False).astype(int)
    bed_num = (
        bed_str.str.replace("studio", "0", case=False, regex=False)
        .str.extract(r"(\d+)", expand=False)
    )
    df["bedrooms_num"] = pd.to_numeric(bed_num, errors="coerce")
    df["bedrooms_num"] = df["bedrooms_num"].fillna(df.groupby("type")["bedrooms_num"].transform("median"))
    df["bedrooms_num"] = df["bedrooms_num"].fillna(df["bedrooms_num"].median()).round().astype(int)

    # 7. Extract bathrooms_num
    bath_num = df["bathrooms"].astype(str).str.extract(r"(\d+)", expand=False)
    df["bathrooms_num"] = pd.to_numeric(bath_num, errors="coerce")
    df["bathrooms_num"] = df["bathrooms_num"].fillna(df.groupby("type")["bathrooms_num"].transform("median"))
    df["bathrooms_num"] = df["bathrooms_num"].fillna(df["bathrooms_num"].median()).round().astype(int)

    # 8. Clean payment_method
    df["payment_method"] = np.where(
        df["payment_method"].isna(),
        np.where(df["down_payment"] > 0, "Installments", "Cash"),
        df["payment_method"],
    )

    # 9. Split location into governorate, city, compound
    df[["governorate", "city", "compound"]] = df["location"].apply(split_location)

    # 10. Extract finishing and key amenities from description
    desc = df["description"].fillna("").astype(str)
    df["finishing"] = desc.apply(extract_finishing)
    df["has_pool"] = desc.str.contains(r"pool|حمام سباحة", case=False, regex=True).astype(int)
    df["has_garden"] = desc.str.contains(r"garden|حديقة", case=False, regex=True).astype(int)
    df["sea_view"] = desc.str.contains(r"sea view|lagoon|beach|بحر", case=False, regex=True).astype(int)

    # 11. Parse available_from date
    avail_dt = pd.to_datetime(df["available_from"], errors="coerce")
    df["available_year"] = avail_dt.dt.year.fillna(2025).astype(int)
    df["available_month"] = avail_dt.dt.month.fillna(9).astype(int)

    # 12. Filter unrealistic scraping outliers
    df["price_per_sqm"] = df["price"] / df["size_sqm"]
    df = df[
        (df["price"] >= 200_000)
        & (df["price"] <= 400_000_000)
        & (df["size_sqm"] >= 25)
        & (df["size_sqm"] <= 5_000)
        & (df["price_per_sqm"] >= 2_000)
        & (df["price_per_sqm"] <= 350_000)
    ].copy()

    # Keep clean modeling columns (drop price_per_sqm before saving to avoid target leakage)
    final_cols = [
        "type",
        "governorate",
        "city",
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
    print(f"Cleaned rows : {len(cleaned_df)} (Removed {initial_rows - len(cleaned_df)} invalid/outlier rows)")
    print(f"Nulls left   : {cleaned_df.isnull().sum().sum()}")
    print(f"Saved to     : {PROCESSED_PATH}")
    print("\n=== Sample Cleaned Data ===")
    print(cleaned_df.head(5).to_string())


if __name__ == "__main__":
    clean_dataset()