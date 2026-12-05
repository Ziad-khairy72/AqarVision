import logging
import os
import sys
import uuid
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import UnidentifiedImageError
from pydantic import BaseModel, Field

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.cv.predict import predict_image
from src.ml.predict import get_metadata, predict_price
from src.nlp.predict import ask_aqarvision

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("aqarvision.api")

ALLOWED_IMAGE_TYPES = {"image/jpeg", "image/png", "image/webp"}
MAX_IMAGE_SIZE_BYTES = 5 * 1024 * 1024  # 5 MB
CV_CONFIDENCE_THRESHOLD = 0.5

app = FastAPI(
    title="AqarVision AI API",
    description="Backend API for Egyptian Real Estate Price Prediction, NLP Chatbot, and Computer Vision",
    version="1.3.0",
)

# "*" is for local development only; set ALLOWED_ORIGINS in production (comma-separated)
raw_origins = os.getenv("ALLOWED_ORIGINS", "*")
allowed_origins = [origin.strip() for origin in raw_origins.split(",") if origin.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------- Schemas ----------
class PropertyInput(BaseModel):
    type: str = Field(..., description="Property type (e.g., Apartment, Villa, Chalet)")
    governorate: str = Field(..., description="Governorate name")
    city: str = Field(..., description="City name")
    district: str = Field(..., description="District name")
    compound: str = Field(..., description="Compound name or Non-Compound")
    size_sqm: float = Field(..., gt=0, description="Area in square meters")
    bedrooms_num: int = Field(..., ge=0, description="Number of bedrooms")
    bathrooms_num: int = Field(..., ge=0, description="Number of bathrooms")
    has_maid_room: bool = Field(False, description="True if maid room exists")
    finishing: str = Field("Not Specified", description="Finishing status")
    has_pool: bool = Field(False, description="True if pool exists")
    has_garden: bool = Field(False, description="True if garden exists")
    sea_view: bool = Field(False, description="True if sea/lagoon view exists")
    payment_method: Literal["Cash", "Installments"] = Field("Installments", description="Cash or Installments")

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
                "has_maid_room": False,
                "finishing": "Fully Finished",
                "has_pool": False,
                "has_garden": False,
                "sea_view": False,
                "payment_method": "Installments",
            }
        }
    }

    def to_model_dict(self) -> dict[str, Any]:
        """Convert to the dict format the ML model expects (flags as 0/1)."""
        data = self.model_dump()
        for flag in ("has_maid_room", "has_pool", "has_garden", "sea_view"):
            data[flag] = int(data[flag])
        return data


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, description="User question in Arabic or English")
    session_id: str = Field(
        default_factory=lambda: str(uuid.uuid4()),
        description="Chat session ID. Send it back on every follow-up message to keep the same session.",
    )


class ChatResponse(BaseModel):
    session_id: str
    reply: str
    status: str


class ImageAnalysisResponse(BaseModel):
    filename: str | None
    size_bytes: int
    room_type: str
    room_confidence: float
    style: str
    style_confidence: float
    confidence: float
    room_probs: dict[str, float]
    style_probs: dict[str, float]
    is_confident: bool


class StatusResponse(BaseModel):
    status: str
    service: str | None = None


# ---------- Endpoints ----------
@app.get("/", response_model=StatusResponse)
def root():
    return {"status": "running", "service": "AqarVision API"}


@app.get("/health", response_model=StatusResponse)
def health_check():
    return {"status": "healthy"}


@app.get("/metadata")
def fetch_metadata():
    try:
        return get_metadata()
    except Exception as exc:
        logger.exception("Failed to load metadata")
        raise HTTPException(status_code=500, detail="Unable to load property metadata.") from exc


@app.post("/predict")
def predict_property_price(payload: PropertyInput):
    try:
        return predict_price(payload.to_model_dict())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Unexpected error during price prediction")
        raise HTTPException(status_code=500, detail="Internal error while calculating property price.") from exc


@app.post("/chat", response_model=ChatResponse)
def chat_with_assistant(payload: ChatRequest):
    try:
        reply_text = ask_aqarvision(payload.message)
        return {
            "session_id": payload.session_id,
            "reply": reply_text,
            "status": "success",
        }
    except Exception as exc:
        logger.exception("Unexpected error during NLP chatbot response")
        raise HTTPException(status_code=500, detail="Internal error while generating chatbot response.") from exc


@app.post("/analyze-image", response_model=ImageAnalysisResponse)
def analyze_property_image(file: UploadFile = File(...)):
    if file.content_type not in ALLOWED_IMAGE_TYPES:
        raise HTTPException(status_code=415, detail="Unsupported image type. Allowed: JPEG, PNG, WEBP.")

    # Read up to MAX + 1 byte so oversized uploads can't exhaust RAM
    image_bytes = file.file.read(MAX_IMAGE_SIZE_BYTES + 1)
    if len(image_bytes) > MAX_IMAGE_SIZE_BYTES:
        raise HTTPException(status_code=413, detail="Image too large. Maximum allowed size is 5MB.")

    try:
        result = predict_image(image_bytes)
    except UnidentifiedImageError as exc:
        raise HTTPException(status_code=400, detail="Invalid or corrupted image file.") from exc
    except FileNotFoundError as exc:
        logger.exception("CV model file not found")
        raise HTTPException(status_code=503, detail="Image analysis model is not available.") from exc
    except Exception as exc:
        logger.exception("Unexpected error during image analysis")
        raise HTTPException(status_code=500, detail="Internal error while analyzing the image.") from exc

    return {
        "filename": file.filename,
        "size_bytes": len(image_bytes),
        "is_confident": result["confidence"] >= CV_CONFIDENCE_THRESHOLD,
        **result,
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "api.main:app",
        host="127.0.0.1",
        port=8000,
        reload=True,
        reload_dirs=[str(ROOT_DIR / "api"), str(ROOT_DIR / "src")],
    )