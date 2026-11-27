import os
os.environ["GIT_PYTHON_REFRESH"] = "quiet"

import json
from pathlib import Path
import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_PATH = BASE_DIR / "data" / "processed" / "cleaned_listings.csv"
MODEL_PATH = BASE_DIR / "models" / "price_model.pkl"
METADATA_PATH = BASE_DIR / "models" / "model_metadata.json"
MLFLOW_DB_URI = f"sqlite:///{(BASE_DIR / 'mlflow.db').as_posix()}"


def build_preprocessor(num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=5), cat_cols),
        ]
    )


def train_and_evaluate() -> None:
    print("Loading cleaned dataset...")
    df = pd.read_csv(DATA_PATH)

    # Exclude down_payment so the model predicts pure fair market value from property specs
    feature_cols = [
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
    ]
    target_col = "price"

    cat_cols = ["type", "governorate", "city", "compound", "finishing", "payment_method"]
    num_cols = [c for c in feature_cols if c not in cat_cols]

    X = df[feature_cols]
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    models = {
        "Ridge_Regression": Ridge(alpha=10.0),
        "Random_Forest": RandomForestRegressor(
            n_estimators=150, max_depth=20, min_samples_leaf=3, n_jobs=-1, random_state=42
        ),
        "XGBoost_Regressor": XGBRegressor(
            n_estimators=400,
            learning_rate=0.06,
            max_depth=8,
            subsample=0.8,
            colsample_bytree=0.8,
            n_jobs=-1,
            random_state=42,
        ),
    }

    mlflow.set_tracking_uri(MLFLOW_DB_URI)
    mlflow.set_experiment("AqarVision_Price_Prediction")

    best_score = -np.inf
    best_model_name = ""
    best_pipeline = None
    results_summary = []

    for name, base_regressor in models.items():
        print(f"Training {name}...")
        with mlflow.start_run(run_name=name):
            preprocessor = build_preprocessor(num_cols, cat_cols)

            # Log-transform target to handle skewed real estate prices accurately
            reg_with_log_target = TransformedTargetRegressor(
                regressor=base_regressor,
                func=np.log1p,
                inverse_func=np.expm1,
            )

            pipeline = Pipeline(
                steps=[
                    ("preprocessor", preprocessor),
                    ("model", reg_with_log_target),
                ]
            )

            pipeline.fit(X_train, y_train)
            preds = pipeline.predict(X_test)

            r2 = r2_score(y_test, preds)
            mae = mean_absolute_error(y_test, preds)
            rmse = root_mean_squared_error(y_test, preds)
            mape = mean_absolute_percentage_error(y_test, preds) * 100

            mlflow.log_param("model_type", name)
            mlflow.log_param("train_rows", len(X_train))
            mlflow.log_param("test_rows", len(X_test))
            mlflow.log_metric("r2_score", r2)
            mlflow.log_metric("mae_egp", mae)
            mlflow.log_metric("rmse_egp", rmse)
            mlflow.log_metric("mape_percent", mape)
            mlflow.sklearn.log_model(
                pipeline, name="model", serialization_format="cloudpickle"
            )

            results_summary.append(
                {"Model": name, "R2": round(r2, 4), "MAE (EGP)": round(mae, 0), "MAPE (%)": round(mape, 2)}
            )

            if r2 > best_score:
                best_score = r2
                best_model_name = name
                best_pipeline = pipeline

    print("\n=== Model Comparison Summary ===")
    print(pd.DataFrame(results_summary).to_string(index=False))

    # Save best model
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, MODEL_PATH)

    # Save UI/API metadata for dropdowns
    metadata = {
        "best_model": best_model_name,
        "r2_score": round(best_score, 4),
        "feature_columns": feature_cols,
        "types": sorted(df["type"].unique().tolist()),
        "governorates": sorted(df["governorate"].unique().tolist()),
        "cities_by_governorate": {
            gov: sorted(sub["city"].unique().tolist())
            for gov, sub in df.groupby("governorate")
        },
        "compounds_by_city": {
            city: sorted(sub["compound"].unique().tolist())
            for city, sub in df.groupby("city")
        },
        "finishing_options": sorted(df["finishing"].unique().tolist()),
        "payment_methods": sorted(df["payment_method"].unique().tolist()),
    }
    with open(METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    print(f"\nBest Model Saved : {best_model_name} (R2 = {best_score:.4f})")
    print(f"Model File       : {MODEL_PATH}")
    print(f"Metadata File    : {METADATA_PATH}")


if __name__ == "__main__":
    train_and_evaluate()