# Backend integration

## Endpoints used (schemas read from `api/main.py`)
| Endpoint | Request | Response fields used |
|---|---|---|
| `GET /health` | – | `status == "healthy"` |
| `GET /metadata` | – | `types, governorates, cities_by_governorate, districts_by_city, compounds_by_city, finishing_options, payment_methods, range_ratio_low/high, test_*` |
| `POST /predict` | JSON `PropertyInput`: `type, governorate, city, district, compound, size_sqm, bedrooms_num, bathrooms_num, has_maid_room, finishing, has_pool, has_garden, sea_view, payment_method` (flags sent as booleans) | `predicted_price_egp, price_range_egp{min_egp,max_egp}, price_per_sqm_egp, model_used` |
| `POST /chat` | JSON `{message, session_id}` | `session_id, reply, status` |
| `POST /analyze-image` | multipart field `file` (JPEG/PNG/WEBP ≤ 5 MB) | `room_type, room_confidence, style, style_confidence, confidence, room_probs, style_probs, is_confident` |

`app/api_client.py` is the only module that performs HTTP. It never raises; it returns an `ApiResult` with a
user-readable message (unreachable, timeout, 413/415/422/503 hints, pydantic 422 detail flattened).
Timeouts (connect, read): health 3/5 s, metadata 3/15, predict 3/30, chat 3/90, image 3/90.

## Findings from the repository snapshot
1. **`models/cv_model.pth` is missing** → `/analyze-image` returns HTTP 503. The page shows a clear message; no fake
   predictions are produced. Add the trained checkpoint to enable the page.
2. **Chat memory is not implemented.** `/chat` accepts and echoes `session_id`, but `ask_aqarvision(question)` only
   receives the latest message. The UI keeps history locally and says so.
3. **No Gemini key shipped.** Without `GEMINI_API_KEY` the backend replies with raw dataset matches
   (prefixed `[نتائج البحث المباشر…]`); the UI detects the prefix and labels the answer.
4. `requirements.txt` in the repo was UTF-16 (converted to UTF-8 in the inspection pack); its pins (e.g. pandas 3.1.2,
   numpy 2.5.5) were not changed. `requirements-frontend.txt` uses lower bounds only.
5. Metadata city names (e.g. "New Cairo City") differ from CSV city names ("New Cairo"), so benchmark matching is by
   compound name only; unmatched compounds show "no benchmark" rather than a guess.
6. `/predict` range = model's empirical 80% interval (×0.594 – ×1.5921); hold-out MAPE is 37.98%. The UI and PDF state this.
7. Dataset caveats: `priceEgp` has 4 missing values and `pricePerSqmEgp` 90; payment fields are sparse (e.g. `installmentYears`
   657 missing). Charts/tables use medians and say how many rows contribute.

## Verification status (honest)
Run in the build sandbox (no internet: Streamlit, Plotly, FastAPI, XGBoost, torch could not be installed):
- ✅ 22 unit tests pass: API client vs. a local mock HTTP server (success, 422, 413, 503, bad JSON, connection refused, timeout),
  data aggregations on the real CSVs, `/predict` payload fields == `PropertyInput` fields == `feature_columns`, PDF generation
  (visually inspected page 1), upload validation, i18n key parity.
- ✅ All modules compile; imports resolve **against stubbed `streamlit`/`plotly`**.
- ❌ **Not run:** the Streamlit UI itself (no page rendered in a browser, no screenshots, mobile layout, RTL appearance, dependent
  dropdown behaviour, chat flow), real Plotly rendering, the real backend (`/predict` with the pickle, `/chat`, `/analyze-image`),
  and Arabic shaping in the PDF title (needs `arabic-reshaper`/`python-bidi`; skipped silently if absent).
- Streamlit version differences: full-width kwargs are chosen at import (`width="stretch"` vs `use_container_width`); `streamlit>=1.50` is the target.

First thing to do on your machine: start both servers and click through each page; report any traceback.

## Files
Created: everything under `app/`, `tests/`, `docs/`, `requirements-frontend.txt`, `.env.example`, `README_FRONTEND.md`.
Modified: none of the backend files (`api/`, `src/`, `models/`, `data/`, original `requirements.txt`, `README.md`).
