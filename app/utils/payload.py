"""Builds the exact POST /predict body (mirrors PropertyInput in api/main.py)."""
from __future__ import annotations

PREDICT_FIELDS = ("type", "governorate", "city", "district", "compound", "size_sqm", "bedrooms_num",
                  "bathrooms_num", "has_maid_room", "finishing", "has_pool", "has_garden", "sea_view",
                  "payment_method")


def build_predict_payload(*, ptype, governorate, city, district, compound, size_sqm, bedrooms, bathrooms,
                          maid, finishing, pool, garden, sea_view, payment) -> dict:
    return {
        "type": ptype, "governorate": governorate, "city": city, "district": district, "compound": compound,
        "size_sqm": float(size_sqm), "bedrooms_num": int(bedrooms), "bathrooms_num": int(bathrooms),
        "has_maid_room": bool(maid), "finishing": finishing, "has_pool": bool(pool),
        "has_garden": bool(garden), "sea_view": bool(sea_view), "payment_method": payment,
    }
