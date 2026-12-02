import sys
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.ml.predict import get_metadata, predict_price

app = FastAPI(
    title="AqarVision AI API",
    description="Backend API for Egyptian Real Estate Price Prediction, NLP Chatbot, and Computer Vision",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class PropertyInput(BaseModel):
    type: str = Field(..., description="Property type (e.g., Apartment, Villa, Chalet)")
    governorate: str = Field(..., description="Governorate name")
    city: str = Field(..., description="City name")
    district: str = Field(..., description="District name")
    compound: str = Field(..., description="Compound name or Non-Compound")
    size_sqm: float = Field(..., gt=0, description="Area in square meters")
    bedrooms_num: int = Field(..., ge=0, description="Number of bedrooms")
    bathrooms_num: int = Field(..., ge=0, description="Number of bathrooms")
    has_maid_room: int = Field(0, ge=0, le=1, description="1 if maid room exists, else 0")
    finishing: str = Field("Not Specified", description="Finishing status")
    has_pool: int = Field(0, ge=0, le=1, description="1 if pool exists, else 0")
    has_garden: int = Field(0, ge=0, le=1, description="1 if garden exists, else 0")
    sea_view: int = Field(0, ge=0, le=1, description="1 if sea/lagoon view exists, else 0")
    payment_method: str = Field("Installments", description="Cash or Installments")

    model_config = {
        "json_schema_extra": {
            "example": {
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
        }
    }


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, description="User question in Arabic or English")
    session_id: Optional[str] = "default"


@app.get("/")
def health_check():
    return {"status": "running", "service": "AqarVision API"}


@app.get("/metadata")
def fetch_metadata():
    try:
        return get_metadata()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to load metadata: {exc}") from exc


@app.post("/predict")
def predict_property_price(payload: PropertyInput):
    try:
        return predict_price(payload.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction error: {exc}") from exc


@app.post("/chat")
def chat_with_assistant(payload: ChatRequest):
    # TODO (Mirna): Replace with NLP chatbot response
    return {
        "reply": f"[NLP Placeholder] استلمت سؤالك: '{payload.message}'. سيتم ربط موديل الشات بوت هنا.",
        "status": "placeholder",
    }


@app.post("/analyze-image")
async def analyze_property_image(file: UploadFile = File(...)):
    # TODO (Shahd): Replace with Computer Vision image analysis
    return {
        "filename": file.filename,
        "content_type": file.content_type,
        "analysis": "[CV Placeholder] سيتم ربط موديل تحليل صور العقارات والتشطيب هنا.",
        "status": "placeholder",
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("api.main:app", host="127.0.0.1", port=8000, reload=True)
