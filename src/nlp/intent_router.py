import re
import pandas as pd
from src.nlp.vector_store import load_dataframes, get_vector_store

ARABIC_TO_ENGLISH_LOCATIONS = {
    "مدينتي": "Madinaty",
    "التجمع": "New Cairo",
    "القاهرة الجديدة": "New Cairo",
    "الشيخ زايد": "Sheikh Zayed",
    "زايد": "Sheikh Zayed",
    "اكتوبر": "6th of October",
    "أكتوبر": "6th of October",
    "العاصمة": "New Capital",
    "العاصمة الادارية": "New Capital",
    "المعادي": "Maadi",
    "الساحل": "North Coast",
    "العين السخنة": "Ain Sokhna",
    "الشروق": "El Shorouk",
    "المستقبل": "Mostakbal City",
    "اسكندرية": "Alexandria",
    "الإسكندرية": "Alexandria",
}

PROPERTY_TYPE_MAP = {
    "شقة": "Apartment",
    "شقق": "Apartment",
    "apartment": "Apartment",
    "فيلا": "Villa",
    "فيلات": "Villa",
    "villa": "Villa",
    "دوبلكس": "Duplex",
    "duplex": "Duplex",
    "توين هاوس": "Twin House",
    "twin house": "Twin House",
    "تاون هاوس": "Townhouse",
    "townhouse": "Townhouse",
    "بنتهاوس": "Penthouse",
    "penthouse": "Penthouse",
    "شاليه": "Chalet",
    "chalet": "Chalet",
    "ستوديو": "Studio",
    "studio": "Studio",
}


def detect_intent(question: str) -> str:
    q = question.lower()
    search_keywords = [
        "شقة", "شقق", "فيلا", "دوبلكس", "شاليه", "بنتهاوس", "ستوديو",
        "عايز", "ابحث", "مطلوب", "غرف", "غرفة", "غرفتين",
        "apartment", "villa", "duplex", "chalet", "find", "looking for", "bedroom", "buy"
    ]
    benchmark_keywords = [
        "متوسط", "سعر المتر", "مقارنة", "مطور",
        "average", "price per sqm", "per meter", "sqm", "benchmark", "developer"
    ]

    if any(word in q for word in search_keywords):
        return "property_search"
    if any(word in q for word in benchmark_keywords):
        return "benchmark"
    return "general_rag"


def extract_parameters(question: str, df: pd.DataFrame) -> dict:
    q = question.lower()
    params = {"location": None, "property_type": None, "max_price": None, "bedrooms": None}

    for ar_name, en_name in ARABIC_TO_ENGLISH_LOCATIONS.items():
        if ar_name in q:
            params["location"] = en_name
            break

    if not params["location"] and not df.empty:
        for col in ["city", "district", "compoundName"]:
            if col in df.columns:
                for val in df[col].dropna().unique():
                    if str(val).lower() in q and len(str(val)) > 2:
                        params["location"] = str(val)
                        break
            if params["location"]:
                break

    for key, mapped_type in PROPERTY_TYPE_MAP.items():
        if key in q:
            params["property_type"] = mapped_type
            break

    million_match = re.search(r"(\d+(?:\.\d+)?)\s*(?:مليون|million|m\b)", q)
    if million_match:
        params["max_price"] = float(million_match.group(1)) * 1_000_000
    else:
        num_match = re.search(r"(?:under|less than|تحت|اقل من|بحد اقصى)\s*(\d{6,9})", q)
        if num_match:
            params["max_price"] = float(num_match.group(1))

    if "غرفتين" in q:
        params["bedrooms"] = 2
    elif re.search(r"\bغرفة\b", q) and not re.search(r"\d+\s*غرفة", q):
        params["bedrooms"] = 1
    else:
        bed_match = re.search(r"(\d+)\s*(?:غرف|غرفة|bedrooms?|beds?)", q)
        if bed_match:
            params["bedrooms"] = int(bed_match.group(1))

    return params


def search_properties(df: pd.DataFrame, params: dict) -> pd.DataFrame:
    if df.empty:
        return df

    filtered = df.copy()

    if params["location"]:
        loc = params["location"].lower()
        loc_mask = pd.Series(False, index=filtered.index)
        for col in ["city", "district", "compoundName"]:
            if col in filtered.columns:
                loc_mask |= filtered[col].astype(str).str.lower().str.contains(loc, na=False)
        filtered = filtered[loc_mask]

    if params["property_type"] and "propertyType" in filtered.columns:
        filtered = filtered[
            filtered["propertyType"].astype(str).str.lower() == params["property_type"].lower()
        ]

    if params["max_price"] and "priceEgp" in filtered.columns:
        filtered = filtered[pd.to_numeric(filtered["priceEgp"], errors="coerce") <= params["max_price"]]

    if params["bedrooms"] and "bedrooms" in filtered.columns:
        filtered = filtered[pd.to_numeric(filtered["bedrooms"], errors="coerce") == params["bedrooms"]]

    return filtered


def route_question(question: str) -> dict:
    df_listings, df_benchmarks = load_dataframes()
    intent = detect_intent(question)
    params = extract_parameters(question, df_listings)

    if intent == "property_search":
        results = search_properties(df_listings, params)
        if results.empty:
            vector_db = get_vector_store()
            docs = vector_db.similarity_search(question, k=5)
            return {"source": "vector_fallback", "params": params, "results": docs}
        return {"source": "listings", "params": params, "results": results}

    elif intent == "benchmark" and not df_benchmarks.empty:
        results = search_properties(df_benchmarks, params)
        return {"source": "benchmarks", "params": params, "results": results}

    else:
        vector_db = get_vector_store()
        docs = vector_db.similarity_search(question, k=5)
        return {"source": "vector_rag", "params": params, "results": docs}