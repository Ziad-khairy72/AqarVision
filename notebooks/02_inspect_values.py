from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_DIR / "data" / "raw" / "egypt_real_estate_listings.csv"

df = pd.read_csv(DATA_PATH)

cols_to_check = [
    'price', 'down_payment', 'type', 'size',
    'bedrooms', 'bathrooms', 'payment_method',
    'available_from', 'location'
]

for col in cols_to_check:
    print(f"\n=== {col} (Unique: {df[col].nunique()} | Nulls: {df[col].isnull().sum()}) ===")
    print(df[col].value_counts(dropna=False).head(6))