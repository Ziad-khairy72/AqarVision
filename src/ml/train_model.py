import os
os.environ["GIT_PYTHON_REFRESH"] = "quiet"

import json
from pathlib import Path
import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    median_absolute_error,
    r2_score,
    root_mean_squared_error,
    root_mean_squared_log_error,
)
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_PATH = BASE_DIR / "data" / "processed" / "cleaned_listings.csv"
MODEL_PATH = BASE_DIR / "models" / "price_model.pkl"
METADATA_PATH = BASE_DIR / "models" / "model_metadata.json"
MLFLOW_DB_URI = f"sqlite:///{(BASE_DIR / 'mlflow.db').as_posix()}"


def build_preprocessor(num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
    num_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", min_frequency=5)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", num_pipeline, num_cols),
            ("cat", cat_pipeline, cat_cols),
        ]
    )


def build_pipeline(base_regressor, num_cols: list[str], cat_cols: list[str]) -> Pipeline:
    preprocessor = build_preprocessor(num_cols, cat_cols)
    reg_with_log_target = TransformedTargetRegressor(
        regressor=base_regressor,
        func=np.log1p,
        inverse_func=np.expm1,
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", reg_with_log_target),
        ]
    )


def train_and_evaluate() -> None:
    print("Loading cleaned dataset...")
    df = pd.read_csv(DATA_PATH)

    # down_payment is excluded so the model predicts fair market value from property specs only
    feature_cols = [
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
    ]
    target_col = "price"

    cat_cols = ["type", "governorate", "city", "district", "compound", "finishing", "payment_method"]
    num_cols = [c for c in feature_cols if c not in cat_cols]

    X = df[feature_cols]
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # n_jobs=-1 is used inside the models only (cross_validate runs sequentially)
    # to avoid nested parallelism slowing everything down.
    models = {
        "Ridge_Regression": Ridge(alpha=10.0),
        "Random_Forest": RandomForestRegressor(
            n_estimators=200, max_depth=18, min_samples_leaf=4, n_jobs=-1, random_state=42
        ),
        "XGBoost_Regressor": XGBRegressor(
            n_estimators=500,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=1.0,
            reg_lambda=2.0,
            n_jobs=-1,
            random_state=42,
        ),
    }

    mlflow.set_tracking_uri(MLFLOW_DB_URI)
    mlflow.set_experiment("AqarVision_Price_Prediction_v2")

    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    best_cv_rmsle = np.inf  # lower is better
    best_cv_r2 = -np.inf
    best_model_name = ""
    best_base_regressor = None
    cv_summary = []

    print("\nRunning 5-Fold Cross-Validation on Training Set...")
    for name, base_regressor in models.items():
        print(f"Evaluating {name} via CV...")
        with mlflow.start_run(run_name=f"{name}_CV"):
            pipeline = build_pipeline(base_regressor, num_cols, cat_cols)
            scores = cross_validate(
                pipeline,
                X_train,
                y_train,
                cv=cv,
                scoring={
                    "r2": "r2",
                    "neg_mae": "neg_mean_absolute_error",
                    "neg_rmsle": "neg_root_mean_squared_log_error",
                },
                n_jobs=1,
            )

            mean_cv_r2 = float(np.mean(scores["test_r2"]))
            std_cv_r2 = float(np.std(scores["test_r2"]))
            mean_cv_mae = float(-np.mean(scores["test_neg_mae"]))
            mean_cv_rmsle = float(-np.mean(scores["test_neg_rmsle"]))

            mlflow.log_param("model_type", name)
            mlflow.log_param("cv_folds", 5)
            mlflow.log_metric("cv_r2_mean", mean_cv_r2)
            mlflow.log_metric("cv_r2_std", std_cv_r2)
            mlflow.log_metric("cv_mae_mean_egp", mean_cv_mae)
            mlflow.log_metric("cv_rmsle_mean", mean_cv_rmsle)

            cv_summary.append(
                {
                    "Model": name,
                    "CV RMSLE": round(mean_cv_rmsle, 4),
                    "CV R2 Mean": round(mean_cv_r2, 4),
                    "CV R2 Std": round(std_cv_r2, 4),
                    "CV MAE (EGP)": round(mean_cv_mae, 0),
                }
            )

            # Model selection uses RMSLE (log scale), which is less dominated by very expensive listings
            if mean_cv_rmsle < best_cv_rmsle:
                best_cv_rmsle = mean_cv_rmsle
                best_cv_r2 = mean_cv_r2
                best_model_name = name
                best_base_regressor = base_regressor

    print("\n=== 5-Fold Cross-Validation Summary (Model Selection by lowest RMSLE) ===")
    print(pd.DataFrame(cv_summary).to_string(index=False))

    # Fit winning model on the full training set and evaluate ONCE on the hold-out test set
    print(f"\nFitting best model ({best_model_name}) on full train set & evaluating on hold-out test set...")
    final_pipeline = build_pipeline(best_base_regressor, num_cols, cat_cols)
    final_pipeline.fit(X_train, y_train)
    test_preds = np.clip(final_pipeline.predict(X_test), a_min=0, a_max=None)

    test_r2 = float(r2_score(y_test, test_preds))
    test_mae = float(mean_absolute_error(y_test, test_preds))
    test_medae = float(median_absolute_error(y_test, test_preds))
    test_rmse = float(root_mean_squared_error(y_test, test_preds))
    test_rmsle = float(root_mean_squared_log_error(y_test, test_preds))
    test_mape = float(mean_absolute_percentage_error(y_test, test_preds) * 100)

    # Empirical price range: 10th-90th percentile of actual/predicted ratio on the test set (~80% coverage)
    ratio = y_test.to_numpy() / np.clip(test_preds, 1.0, None)
    range_ratio_low, range_ratio_high = (float(v) for v in np.quantile(ratio, [0.10, 0.90]))

    with mlflow.start_run(run_name=f"{best_model_name}_Final_Test"):
        mlflow.log_param("selected_model", best_model_name)
        mlflow.log_metric("test_r2", test_r2)
        mlflow.log_metric("test_mae_egp", test_mae)
        mlflow.log_metric("test_medae_egp", test_medae)
        mlflow.log_metric("test_rmse_egp", test_rmse)
        mlflow.log_metric("test_rmsle", test_rmsle)
        mlflow.log_metric("test_mape_percent", test_mape)
        mlflow.log_metric("range_ratio_low", range_ratio_low)
        mlflow.log_metric("range_ratio_high", range_ratio_high)
        mlflow.sklearn.log_model(final_pipeline, name="model", serialization_format="cloudpickle")

    print("\n=== Final Hold-Out Test Metrics ===")
    print(f"Selected Model : {best_model_name}")
    print(f"Test R2        : {test_r2:.4f}")
    print(f"Test MAE       : {test_mae:,.0f} EGP")
    print(f"Test MedAE     : {test_medae:,.0f} EGP")
    print(f"Test RMSE      : {test_rmse:,.0f} EGP")
    print(f"Test RMSLE     : {test_rmsle:.4f}")
    print(f"Test MAPE      : {test_mape:.2f}%")
    print(f"Price range    : x{range_ratio_low:.2f} to x{range_ratio_high:.2f} of the prediction (80% interval)")

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_pipeline, MODEL_PATH)

    metadata = {
        "best_model": best_model_name,
        "cv_rmsle": round(best_cv_rmsle, 4),
        "cv_r2_score": round(best_cv_r2, 4),
        "test_r2_score": round(test_r2, 4),
        "test_mae_egp": round(test_mae, 2),
        "test_medae_egp": round(test_medae, 2),
        "test_rmsle": round(test_rmsle, 4),
        "test_mape_percent": round(test_mape, 2),
        "range_ratio_low": round(range_ratio_low, 4),
        "range_ratio_high": round(range_ratio_high, 4),
        "feature_columns": feature_cols,
        "library_versions": {
            "scikit_learn": sklearn.__version__,
            "xgboost": xgboost.__version__,
            "pandas": pd.__version__,
            "joblib": joblib.__version__,
        },
        "types": sorted(df["type"].unique().tolist()),
        "governorates": sorted(df["governorate"].unique().tolist()),
        "cities_by_governorate": {
            gov: sorted(sub["city"].unique().tolist())
            for gov, sub in df.groupby("governorate")
        },
        "districts_by_city": {
            city: sorted(sub["district"].unique().tolist())
            for city, sub in df.groupby("city")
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

    print(f"\nSaved Model    : {MODEL_PATH}")
    print(f"Saved Metadata : {METADATA_PATH}")


if __name__ == "__main__":
    train_and_evaluate()