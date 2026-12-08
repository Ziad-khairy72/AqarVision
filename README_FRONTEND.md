# AqarVision — Streamlit Frontend

Dark-navy glass dashboard (cyan / violet / amber, animated skyline + network background) for the existing FastAPI backend (`api/main.py`).
The backend is untouched; the frontend only talks to it over HTTP.

## Run

```bash
# 1. backend deps (existing) + frontend deps
pip install -r requirements.txt
pip install -r requirements-frontend.txt

# 2. start the backend (terminal 1, from repo root)
uvicorn api.main:app --port 8000

# 3. start the frontend (terminal 2, from repo root)
streamlit run app/main.py
```

Backend URL: sidebar field, or `AQARVISION_API_URL` env var (default `http://127.0.0.1:8000`).
Chatbot answers need `GEMINI_API_KEY` in a root `.env`; without it the backend returns raw dataset matches
and the chat UI labels them as such.

## Pages
| Page | Backend | Notes |
|---|---|---|
| Dashboard | `GET /health` | KPIs and charts computed from the two CSVs (nothing invented) |
| Price Predictor | `GET /metadata`, `POST /predict` | Governorate → City → District/Compound cascade from metadata |
| AI Assistant | `POST /chat` | Frontend keeps message history + session id; backend answers each question independently |
| Image Analyzer | `POST /analyze-image` | Client-side type/size/validity checks; needs `models/cv_model.pth` on the server |
| Market Explorer | none (CSV) | Filters, city/type/price/compound/developer/payment analysis, CSV export |
| Valuation Report | none (frontend PDF) | Built from the latest prediction with reportlab |

EN/AR toggle in the sidebar (RTL CSS applied for Arabic). Dataset values and backend field values stay in English
because the backend expects them.

## Tests
```bash
python -m unittest discover -s tests -t .
```
Covers the API client (against a local mock HTTP server), data aggregations, the `/predict` payload vs. the
`PropertyInput` fields in `api/main.py`, PDF generation, upload validation, and import smoke tests.
See `docs/BACKEND_INTEGRATION.md` for what has and has not been verified.

## Layout
```
app/  main.py config.py api_client.py
      pages/ components/ utils/ styles/
tests/  docs/  requirements-frontend.txt  .env.example
```
