import pandas as pd
from google import genai
from src.nlp.config import GEMINI_API_KEY, GEMINI_MODEL_ID
from src.nlp.intent_router import route_question


def _format_context(routed: dict) -> str:
    results = routed["results"]

    if isinstance(results, pd.DataFrame):
        if results.empty:
            return "No matching records found in the database."
        rows_text = []
        for idx, (_, row) in enumerate(results.head(8).iterrows(), start=1):
            clean_items = [f"{k}: {v}" for k, v in row.items() if pd.notna(v)]
            rows_text.append(f"{idx}. " + " | ".join(clean_items))
        return "\n".join(rows_text)

    if not results:
        return "No relevant documents found."
    return "\n---\n".join([doc.page_content for doc in results])


def ask_aqarvision(question: str) -> str:
    routed = route_question(question)
    context = _format_context(routed)

    if not GEMINI_API_KEY or "حط_مفتاحك" in GEMINI_API_KEY:
        return f"[نتائج البحث المباشر من الداتا بدون Gemini]\n{context}"

    prompt = f"""
You are AqarVision AI, an expert Egyptian real estate assistant.
Answer the user's question accurately using ONLY the retrieved data below.
- Match the user's language (reply in clear Egyptian/Modern Arabic if asked in Arabic, or English if asked in English).
- Mention key details clearly (Compound/City, Property Type, Area, Price in EGP, and Payment Plan if available).
- Do NOT invent prices, compounds, or properties not present in the context.

Retrieved Data (Source: {routed['source']} | Filters: {routed['params']}):
{context}

User Question: {question}
"""

    try:
        client = genai.Client(api_key=GEMINI_API_KEY)
        response = client.models.generate_content(
            model=GEMINI_MODEL_ID,
            contents=prompt,
        )
        return response.text
    except Exception as e:
        return f"[تعذر الاتصال بـ Gemini ({e}) - دي النتائج المباشرة من الداتا]:\n{context}"


if __name__ == "__main__":
    print("=== تجربة 1 ===")
    print(ask_aqarvision("عايز شقة 3 غرف في مدينتي تحت 6 مليون"))

    print("\n=== تجربة 2 ===")
    print(ask_aqarvision("What is the average price per sqm in New Cairo?"))