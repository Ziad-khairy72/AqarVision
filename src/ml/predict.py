import json
import math
import warnings
from pathlib import Path

import joblib
import pandas as pd
import sklearn
import xgboost

BASE_DIR = Path(__file__).resolve().parents[2]
MODEL_PATH = BASE_DIR / "models" / "price_model.pkl"
METADATA_PATH = BASE_DIR / "models" / "model_metadata.json"

_model = None
_metadata = None


def get_metadata() -> dict:
    global _metadata
    if _metadata is None:
        with open(METADATA_PATH, "r", encoding="utf-8") as f:
            _metadata = json.load(f)
    return _metadata


def get_model():
    global _model
    if _model is None:
        # Warn if library versions differ from the ones used in training (pickles can break across versions)
        saved = get_metadata().get("library_versions", {})
        current = {"scikit_learn": sklearn.__version__, "xgboost": xgboost.__version__}
        for lib, version in current.items():
            if saved.get(lib) and saved[lib] != version:
                warnings.warn(
                    f"{lib} version mismatch: model trained with {saved[lib]}, running {version}. "
                    "Retrain the model if predictions fail or look wrong."
                )
        _model = joblib.load(MODEL_PATH)
    return _model


def predict_price(property_data: dict) -> dict:
    if not isinstance(property_data, dict):
        raise ValueError("property_data must be a dictionary.")

    metadata = get_metadata()
    required_cols = metadata["feature_columns"]

    missing_cols = [col for col in required_cols if col not in property_data or property_data[col] is None]
    if missing_cols:
        raise ValueError(f"Missing required property fields: {missing_cols}")

    try:
        size_sqm = float(property_data["size_sqm"])
    except (TypeError, ValueError) as exc:
        raise ValueError("size_sqm must be a valid positive number.") from exc

    if not math.isfinite(size_sqm) or size_sqm <= 0:
        raise ValueError("size_sqm must be a finite number greater than 0.")

    model = get_model()
    ordered_input = {col: property_data[col] for col in required_cols}
    input_df = pd.DataFrame([ordered_input])

    predicted_egp = max(0.0, float(model.predict(input_df)[0]))
    price_per_sqm = predicted_egp / size_sqm

    # Empirical 80% interval from the hold-out test set; falls back to +/- MAPE for older metadata files
    if "range_ratio_low" in metadata and "range_ratio_high" in metadata:
        min_price_egp = predicted_egp * float(metadata["range_ratio_low"])
        max_price_egp = predicted_egp * float(metadata["range_ratio_high"])
    else:
        margin_ratio = float(metadata.get("test_mape_percent", 25.0)) / 100.0
        min_price_egp = max(0.0, predicted_egp * (1.0 - margin_ratio))
        max_price_egp = predicted_egp * (1.0 + margin_ratio)

    return {
        "predicted_price_egp": round(predicted_egp, 2),
        "price_range_egp": {
            "min_egp": round(min_price_egp, 2),
            "max_egp": round(max_price_egp, 2),
        },
        "price_per_sqm_egp": round(price_per_sqm, 2),
        "model_used": metadata.get("best_model"),
    }


if __name__ == "__main__":
    sample = {
        "type": "Apartment",
        "governorate": "Cairo",
        "city": "New Cairo City",
        "district": "The 5th Settlement",
        "compound": "Taj City",
        "size_sqm": 160,
        "bedrooms_num": 3,
        "bathrooms_num": 2,
        "has_maid_room": 0,
        "finishing": "Fully Finished",
        "has_pool": 0,
        "has_garden": 0,
        "sea_view": 0,
        "payment_method": "Installments",
    }
    print(predict_price(sample))