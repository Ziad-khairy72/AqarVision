from pathlib import Path
import joblib
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]
MODEL_PATH = BASE_DIR / "models" / "price_model.pkl"

_model = None


def get_model():
    global _model
    if _model is None:
        _model = joblib.load(MODEL_PATH)
    return _model


def predict_price(property_data: dict) -> dict:
    model = get_model()
    input_df = pd.DataFrame([property_data])
    predicted_egp = float(model.predict(input_df)[0])
    size_sqm = float(property_data.get("size_sqm", 1))
    price_per_sqm = predicted_egp / max(size_sqm, 1.0)

    return {
        "predicted_price_egp": round(predicted_egp, 2),
        "price_per_sqm_egp": round(price_per_sqm, 2),
    }


if __name__ == "__main__":
    sample = {
        "type": "Apartment",
        "governorate": "Cairo",
        "city": "New Cairo City",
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