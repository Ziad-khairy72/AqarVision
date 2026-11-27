from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_DIR / "data" / "raw" / "egypt_real_estate_listings.csv"

df = pd.read_csv(DATA_PATH)

print("=== 1. Shape & Columns ===")
print(df.shape)
print(df.columns.tolist())

print("\n=== 2. Missing Values ===")
print(df.isnull().sum())

print("\n=== 3. Sample Rows ===")
print(df.head(3).to_string())