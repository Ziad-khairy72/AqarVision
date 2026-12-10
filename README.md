<div align="center">

# 🏠 AqarVision
### ✨ AI-Powered Egyptian Real Estate Valuation, Interior Vision & Bilingual Advisory System ✨

[![DEPI](https://img.shields.io/badge/DEPI-Round%205%20Graduation%20Project-0066CC?style=for-the-badge&logo=microsoft&logoColor=white)](https://depi.gov.eg/)
[![Track](https://img.shields.io/badge/Track-Microsoft%20ML%20Engineer-7B2CBF?style=for-the-badge)](https://github.com/Ziad-khairy72/AqarVision)
[![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Bilingual%20UI-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Azure](https://img.shields.io/badge/Cloud-Microsoft%20Azure-0078D4?style=for-the-badge&logo=microsoftazure&logoColor=white)](https://azure.microsoft.com/)

<br/>

![AqarVision DEPI Infographic](docs/aqarvision_infographic.jpg)

</div>

---

## 🌟 Overview

**AqarVision** is an end-to-end Artificial Intelligence & Machine Learning platform developed for the **Digital Egypt Pioneers Initiative (DEPI) — Round 5** (**Microsoft Machine Learning Engineer Track**, Cohort `CLS MIN5_AIS2_S1`).

> 💡 **Why AqarVision?**  
> Real estate pricing in Egypt often suffers from guesswork, fragmented listings, and manual appraisals that ignore interior finishing. **AqarVision** bridges this gap by combining **tabular ML valuation**, **computer vision interior inspection**, and a **bilingual (Arabic/English) Hybrid RAG advisor** into one unified cloud-ready ecosystem.

---

## 🚀 Core Modules & Capabilities

- 💰 **Intelligent Price Valuation (`XGBoost`):** Predicts fair market value, price per square meter (**EGP/m²**), and a realistic confidence price range across Egyptian cities and compounds—benchmarked directly against local compound averages.
- 📸 **Interior Computer Vision (`ResNet50`):** Analyzes uploaded property photos to automatically classify **room types** (living room, bedroom, kitchen, bathroom, etc.) and **interior design styles** (modern, classic, neo-classic, etc.).
- 🤖 **Bilingual Hybrid RAG Advisor (`ChromaDB` + `Gemini API`):** Combines semantic vector search with structured metadata filtering (city, budget, area) across **18,549 verified listings** to deliver grounded advice in **Arabic & English** without hallucination.
- 🎨 **6-Page Glassmorphism Web App & PDF Reports (`Streamlit`):** Features instant **Arabic (RTL) / English (LTR)** switching, interactive market charts, and one-click downloadable **PDF Valuation Reports**.

---

## 📊 Dataset & Model Performance Benchmarks

| 🧩 Module | 🧠 Model / Engine | 📂 Dataset / Scope | 🎯 Key Evaluation Metrics |
| :--- | :--- | :--- | :--- |
| **💵 Price Prediction** | XGBoost Regressor (`price_model.pkl`) | **18,549** cleaned Egyptian listings (2026) | **R² = 0.7589** \| **MAE = 4.88M EGP** |
| **🛋️ Room Classification** | Fine-tuned ResNet50 (`cv_model.pth`) | Interior property image dataset | **73.19%** Test Accuracy |
| **🎨 Interior Style Detection** | Fine-tuned ResNet50 (`cv_model.pth`) | Interior decor style classes | **58.82%** Test Accuracy |
| **💬 Conversational Advisor** | Hybrid RAG (ChromaDB + Gemini API) | 18,549 listings + compound EGP/m² benchmarks | Grounded bilingual retrieval + source citations |

---

## 🛠️ Technology Stack

| Layer | Technologies & Tools |
| :--- | :--- |
| **📈 Machine Learning & Data** | ![Python](https://img.shields.io/badge/-Python%203.11-3776AB?style=flat-square&logo=python&logoColor=white) ![XGBoost](https://img.shields.io/badge/-XGBoost-EC6C00?style=flat-square) ![Scikit-Learn](https://img.shields.io/badge/-Scikit--Learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white) ![Pandas](https://img.shields.io/badge/-Pandas-150458?style=flat-square&logo=pandas&logoColor=white) ![NumPy](https://img.shields.io/badge/-NumPy-013243?style=flat-square&logo=numpy&logoColor=white) |
| **👁️ Deep Learning & CV** | ![PyTorch](https://img.shields.io/badge/-PyTorch%20(ResNet50)-EE4C2C?style=flat-square&logo=pytorch&logoColor=white) ![OpenCV](https://img.shields.io/badge/-OpenCV-5C3EE8?style=flat-square&logo=opencv&logoColor=white) |
| **🗣️ NLP & Hybrid RAG** | ![ChromaDB](https://img.shields.io/badge/-ChromaDB-FF6F00?style=flat-square) ![Gemini](https://img.shields.io/badge/-Google%20Gemini%20API-4285F4?style=flat-square&logo=google&logoColor=white) |
| **⚙️ Backend & MLOps** | ![FastAPI](https://img.shields.io/badge/-FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white) ![Docker](https://img.shields.io/badge/-Docker-2496ED?style=flat-square&logo=docker&logoColor=white) ![Azure](https://img.shields.io/badge/-Azure%20Container%20Apps-0078D4?style=flat-square&logo=microsoftazure&logoColor=white) ![MLflow](https://img.shields.io/badge/-MLflow-0194E2?style=flat-square&logo=mlflow&logoColor=white) |
| **🖥️ Frontend & Reporting** | ![Streamlit](https://img.shields.io/badge/-Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white) ![Plotly](https://img.shields.io/badge/-Plotly-3F4F75?style=flat-square&logo=plotly&logoColor=white) ![PDF](https://img.shields.io/badge/-PDF%20Report%20Engine-D32F2F?style=flat-square) |

---

## 📁 Repository Architecture

<details>
<summary><b>📂 Click to expand full project directory tree</b></summary>

```text
AqarVision/
├── 🚀 api/                      # FastAPI backend routers, schemas, and inference services
├── 🎨 app/                      # 6-page bilingual Streamlit frontend & PDF report generator
├── 🧠 chroma_db/                # Vector store directory for Hybrid RAG retrieval
├── 📊 data/                     # Cleaned listings (18,549 rows) & compound EGP/m² benchmarks
├── 🖼️ docs/                     # Project documentation & DEPI roadmap infographic
├── 🤖 models/                   # Trained XGBoost (.pkl), ResNet50 (.pth), and metadata files
├── 📓 notebooks/                # EDA, feature engineering, and model experimentation notebooks
├── ⚙️ src/                      # Modular source pipelines (ml/, cv/, nlp/)
├── 🧪 tests/                    # Automated unit and integration tests
├── 🐳 Dockerfile                # Container definition for cloud backend deployment
├── 📦 requirements.txt          # Full backend & ML/DL dependencies
└── 🌐 requirements-frontend.txt # Lightweight dependencies for Streamlit frontend
```

</details>

---

## ⚡ Quick Start Guide

<details>
<summary><b>💻 Click to view Local & Docker setup commands</b></summary>

### 1️⃣ Clone & Configure Environment
```bash
git clone [https://github.com/Ziad-khairy72/AqarVision.git](https://github.com/Ziad-khairy72/AqarVision.git)
cd AqarVision
cp .env.example .env
# Add your GEMINI_API_KEY inside .env
```

### 2️⃣ Run Locally (Two Terminals)
```bash
# Terminal 1: Start FastAPI Backend (port 8000)
pip install -r requirements.txt
uvicorn api.main:app --host 127.0.0.1 --port 8000

# Terminal 2: Start Streamlit Frontend (port 8501)
pip install -r requirements-frontend.txt
streamlit run app/main.py
```

### 3️⃣ Run Backend via Docker
```bash
docker build -t aqarvision-api .
docker run -p 8000:8000 --env-file .env aqarvision-api
```

</details>

---

## 🗺️ Completed Project Roadmap

- [x] **Phase 1:** 🧹 Data Collection, Cleaning & Outlier Handling (**18,549 Clean Listings**)
- [x] **Phase 2:** 📈 Exploratory Data Analysis (EDA) & Compound **EGP/m²** Benchmarking
- [x] **Phase 3:** 🛠️ Spatial Feature Engineering & Leakage-Free Preprocessing Pipeline
- [x] **Phase 4:** 🧠 Tabular Price Modeling (**XGBoost**) & Computer Vision Training (**ResNet50**)
- [x] **Phase 5:** 💬 Bilingual Hybrid RAG Chatbot Integration (**ChromaDB + Gemini API**)
- [x] **Phase 6:** ☁️ Unified FastAPI Backend, 6-Page Streamlit UI & Cloud Deployment

---

## 👥 Meet the Team

| 👤 Team Member | 🎯 Role & Key Contributions |
| :--- | :--- |
| **👑 Ziad Mohamed Khairy** *(Team Leader)* | **📊 Machine Learning & Data Engineering** — Data cleaning, feature engineering, compound benchmarking, and XGBoost valuation modeling |
| **👁️ Shahd Mohamed El-Sagheer** | **📸 Computer Vision Engineer** — Image preprocessing, augmentation, and ResNet50 room type & interior style classification |
| **🗣️ Mirna Karam Ghattas** | **🤖 NLP & Hybrid RAG Engineer** — ChromaDB vector indexing, semantic + metadata retrieval, and bilingual Gemini API advisory |
| **⚙️ Abdelrahman Mahmoud Sayed** | **☁️ Backend & MLOps Engineer** — Unified FastAPI architecture, model serving, Docker containerization, and Azure cloud deployment |
| **🎨 Nourhan Mohamed Mahmoud** | **🖥️ Frontend & UI/UX Engineer** — 6-page bilingual (Arabic/English) Streamlit dashboard, interactive charts, and PDF valuation reports |

---

<div align="center">

**Built with ❤️ by the AqarVision Team**  
*Digital Egypt Pioneers Initiative (DEPI) — Microsoft Machine Learning Engineer Track (2026)*

</div>