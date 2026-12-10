# AqarVision 🏠

**AI-Powered Egyptian Real Estate Valuation, Interior Vision & Bilingual Advisory System**

![AqarVision DEPI Infographic](docs/aqarvision_infographic.jpg)

**AqarVision** is an end-to-end Artificial Intelligence and Machine Learning system developed as a graduation project for the **Digital Egypt Pioneers Initiative (DEPI) — Round 5** (**Microsoft Machine Learning Engineer Track**, Cohort `CLS MIN5_AIS2_S1`).

The platform brings transparency and data-driven intelligence to the Egyptian real estate market by combining **tabular price prediction**, **computer vision interior inspection**, and a **bilingual (Arabic/English) Hybrid RAG advisory chatbot** inside a unified FastAPI backend and a 6-page interactive Streamlit web application.

---

## Key Capabilities & System Modules

1. **Tabular Property Valuation (`XGBoost`):** Predicts fair market price, price per square meter (EGP/m²), and a realistic confidence price range across Egyptian cities and compounds, benchmarked against local compound averages.
2. **Computer Vision Interior Analysis (`ResNet50`):** Classifies uploaded property photos into **room types** (living room, bedroom, kitchen, bathroom, etc.) and **interior design styles** (modern, classic, neo-classic, etc.) using transfer learning in PyTorch.
3. **Bilingual Hybrid RAG Advisor (`ChromaDB` + `Gemini API`):** Combines semantic vector search with structured metadata filtering (city, budget, area) over 18,549 verified Egyptian listings to answer user inquiries in Arabic and English without hallucination.
4. **6-Page Bilingual Web Interface & PDF Reports (`Streamlit`):** Supports instant switching between **Arabic (RTL)** and **English (LTR)** with a dark-navy glassmorphism UI, interactive market explorer charts, and one-click downloadable **PDF valuation reports**.

---

## Dataset & Model Performance Benchmarks

| Component | Model / Engine | Dataset / Scope | Key Evaluation Metrics |
| :--- | :--- | :--- | :--- |
| **Price Prediction** | XGBoost Regressor (`price_model.pkl`) | **18,549** cleaned Egyptian listings (2026) | **R² = 0.7589** \| **MAE = 4.88M EGP** |
| **Room Type Classification** | Fine-tuned ResNet50 (`cv_model.pth`) | Interior property image dataset | **73.19%** Test Accuracy |
| **Interior Style Classification** | Fine-tuned ResNet50 (`cv_model.pth`) | Interior decor style classes | **58.82%** Test Accuracy |
| **Conversational Advisory** | Hybrid RAG (ChromaDB + Gemini API) | 18,549 listings + compound EGP/m² benchmarks | Grounded bilingual retrieval with source listings |

---

## Technology Stack

* **Machine Learning & Data:** Python 3.11, XGBoost, Scikit-Learn, Pandas, NumPy
* **Deep Learning & Computer Vision:** PyTorch, Torchvision (ResNet50), OpenCV, Pillow
* **NLP & Retrieval-Augmented Generation:** ChromaDB, Sentence Embeddings, Google Gemini API
* **Backend & MLOps:** FastAPI, Uvicorn, Pydantic, MLflow, Docker, Microsoft Azure Container Apps
* **Frontend & Visualization:** Streamlit, Plotly, ReportLab / FPDF (PDF Generation)

---

## Repository Structure

```text
AqarVision/
├── api/                    # FastAPI backend routers, schemas, and inference services
├── app/                    # 6-page bilingual Streamlit frontend & PDF report generator
├── chroma_db/              # Vector store directory for Hybrid RAG retrieval
├── data/                   # Cleaned listings (18,549 rows) & compound EGP/m² benchmarks
├── docs/                   # Project documentation & DEPI roadmap infographic
├── models/                 # Trained XGBoost (.pkl), ResNet50 (.pth), and metadata files
├── notebooks/              # EDA, feature engineering, and model experimentation notebooks
├── src/                    # Modular source pipelines (ml/, cv/, nlp/)
├── tests/                  # Automated unit and integration tests
├── Dockerfile              # Container definition for cloud backend deployment
├── requirements.txt        # Full backend & ML/DL dependencies
└── requirements-frontend.txt # Lightweight dependencies for Streamlit frontend
```

---

## Quick Start (Local & Docker)

### 1. Clone & Configure Environment
```bash
git clone [https://github.com/Ziad-khairy72/AqarVision.git](https://github.com/Ziad-khairy72/AqarVision.git)
cd AqarVision
cp .env.example .env
# Add your GEMINI_API_KEY inside .env
```

### 2. Run Locally (Two Terminals)
```bash
# Terminal 1: Start FastAPI Backend (port 8000)
pip install -r requirements.txt
uvicorn api.main:app --host 127.0.0.1 --port 8000

# Terminal 2: Start Streamlit Frontend (port 8501)
pip install -r requirements-frontend.txt
streamlit run app/main.py
```

### 3. Run Backend via Docker
```bash
docker build -t aqarvision-api .
docker run -p 8000:8000 --env-file .env aqarvision-api
```

---

## Completed Project Roadmap

- [x] **Phase 1:** Data Collection, Cleaning & Outlier Handling (18,549 Clean Listings)
- [x] **Phase 2:** Exploratory Data Analysis (EDA) & Compound EGP/m² Benchmarking
- [x] **Phase 3:** Spatial Feature Engineering & Leakage-Free Preprocessing Pipeline
- [x] **Phase 4:** Tabular Price Modeling (XGBoost) & Computer Vision Training (ResNet50)
- [x] **Phase 5:** Bilingual Hybrid RAG Chatbot Integration (ChromaDB + Gemini API)
- [x] **Phase 6:** Unified FastAPI Backend, 6-Page Streamlit UI & Cloud Deployment

---

## Team Members & Roles

| Team Member | Role & Responsibilities |
| :--- | :--- |
| **Ziad Mohamed Khairy** *(Team Leader)* | **Machine Learning & Data Engineering** — Data cleaning, feature engineering, compound benchmarking, and XGBoost valuation modeling |
| **Shahd Mohamed El-Sagheer** | **Computer Vision Engineer** — Image preprocessing, augmentation, and ResNet50 room type & interior style classification |
| **Mirna Karam Ghattas** | **NLP & Hybrid RAG Engineer** — ChromaDB vector indexing, semantic + metadata retrieval, and bilingual Gemini API advisory |
| **Abdelrahman Mahmoud Sayed** | **Backend & MLOps Engineer** — Unified FastAPI architecture, model serving, Docker containerization, and Azure cloud deployment |
| **Nourhan Mohamed Mahmoud** | **Frontend & UI/UX Engineer** — 6-page bilingual (Arabic/English) Streamlit dashboard, interactive charts, and PDF valuation reports |

---
*Developed for the Digital Egypt Pioneers Initiative (DEPI) — Microsoft Machine Learning Engineer Track (2026).*