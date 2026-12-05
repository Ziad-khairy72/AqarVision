import pandas as pd
from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from src.nlp.config import LISTINGS_CSV, BENCHMARKS_CSV, CHROMA_DIR, EMBEDDING_MODEL_NAME


def load_dataframes():
    df_listings = pd.read_csv(LISTINGS_CSV)
    df_benchmarks = pd.read_csv(BENCHMARKS_CSV)
    return df_listings, df_benchmarks


def _row_to_clean_text(row: pd.Series) -> str:
    parts = []
    field_labels = {
        "title": "Title",
        "propertyType": "Property Type",
        "compoundName": "Compound",
        "city": "City",
        "district": "District",
        "priceEgp": "Price (EGP)",
        "areaSqm": "Area (sqm)",
        "bedrooms": "Bedrooms",
        "bathrooms": "Bathrooms",
        "developerName": "Developer",
        "paymentMethod": "Payment",
        "downPaymentEgp": "Down Payment (EGP)",
        "installmentYears": "Installment Years",
        "finishingStatus": "Finishing",
    }
    for col, label in field_labels.items():
        if col in row and pd.notna(row[col]) and str(row[col]).strip() != "":
            parts.append(f"{label}: {row[col]}")
    return " | ".join(parts)


def get_vector_store() -> Chroma:
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)

    if CHROMA_DIR.exists() and any(CHROMA_DIR.iterdir()):
        return Chroma(
            persist_directory=str(CHROMA_DIR),
            embedding_function=embeddings,
        )

    df_listings, _ = load_dataframes()
    documents = []

    for _, row in df_listings.iterrows():
        content = _row_to_clean_text(row)
        if not content:
            continue
        metadata = {
            "city": str(row.get("city", "")),
            "compoundName": str(row.get("compoundName", "")),
            "propertyType": str(row.get("propertyType", "")),
        }
        documents.append(Document(page_content=content, metadata=metadata))

    return Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        persist_directory=str(CHROMA_DIR),
    )