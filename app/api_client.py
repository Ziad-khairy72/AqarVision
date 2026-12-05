"""Centralised, Streamlit-free client for the AqarVision FastAPI backend.

Every method returns an :class:`ApiResult`; nothing here raises on network or HTTP
errors, so UI code can branch on ``result.ok`` and show ``result.message``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import requests

from app.config import DEFAULT_BACKEND_URL, TIMEOUTS


@dataclass
class ApiResult:
    ok: bool
    data: Any = None
    status_code: int | None = None
    error_kind: str | None = None   # connection | timeout | http | invalid_response
    message: str = ""
    detail: str = ""                # raw backend detail, for expanders / logs
    extra: dict = field(default_factory=dict)


def _extract_detail(resp: requests.Response) -> str:
    """Pull a readable message out of a FastAPI error body (string or pydantic list)."""
    try:
        body = resp.json()
    except ValueError:
        return (resp.text or "").strip()[:300]
    detail = body.get("detail") if isinstance(body, dict) else body
    if isinstance(detail, list):  # 422 validation errors
        parts = []
        for item in detail:
            if isinstance(item, dict):
                loc = ".".join(str(p) for p in item.get("loc", []) if p != "body")
                parts.append(f"{loc}: {item.get('msg', '')}".strip(": "))
            else:
                parts.append(str(item))
        return "; ".join(parts)
    return str(detail)


_HTTP_HINTS = {
    400: "The backend rejected the request.",
    413: "The image is larger than the 5 MB limit.",
    415: "Unsupported image type. Use JPG, PNG or WEBP.",
    422: "Some fields are invalid.",
    503: "This AI model is not available on the server.",
}


class AqarVisionClient:
    def __init__(self, base_url: str | None = None, session: requests.Session | None = None):
        self.base_url = (base_url or DEFAULT_BACKEND_URL).rstrip("/")
        self._session = session or requests.Session()

    # ------------------------------------------------------------------ core
    def _request(self, method: str, path: str, timeout_key: str, **kwargs) -> ApiResult:
        url = f"{self.base_url}{path}"
        try:
            resp = self._session.request(method, url, timeout=TIMEOUTS[timeout_key], **kwargs)
        except requests.exceptions.ConnectTimeout:
            return ApiResult(False, error_kind="timeout",
                             message=f"Could not reach the backend at {self.base_url} (connection timed out).")
        except requests.exceptions.ReadTimeout:
            return ApiResult(False, error_kind="timeout",
                             message="The backend took too long to respond. Please try again.")
        except requests.exceptions.ConnectionError:
            return ApiResult(False, error_kind="connection",
                             message=f"Backend unreachable at {self.base_url}. "
                                     "Start it with: uvicorn api.main:app --port 8000")
        except requests.exceptions.RequestException as exc:
            return ApiResult(False, error_kind="connection", message=f"Request failed: {exc}")

        if resp.status_code >= 400:
            detail = _extract_detail(resp)
            hint = _HTTP_HINTS.get(resp.status_code, f"Backend error ({resp.status_code}).")
            msg = f"{hint} {detail}".strip() if detail and detail not in hint else hint
            return ApiResult(False, status_code=resp.status_code, error_kind="http",
                             message=msg, detail=detail)
        try:
            return ApiResult(True, data=resp.json(), status_code=resp.status_code)
        except ValueError:
            return ApiResult(False, status_code=resp.status_code, error_kind="invalid_response",
                             message="The backend returned a response that is not valid JSON.")

    # -------------------------------------------------------------- endpoints
    def root(self) -> ApiResult:
        return self._request("GET", "/", "health")

    def health(self) -> ApiResult:
        return self._request("GET", "/health", "health")

    def metadata(self) -> ApiResult:
        return self._request("GET", "/metadata", "metadata")

    def predict(self, payload: dict) -> ApiResult:
        """payload must follow PropertyInput exactly (booleans for flags)."""
        return self._request("POST", "/predict", "predict", json=payload)

    def chat(self, message: str, session_id: str | None = None) -> ApiResult:
        body: dict[str, Any] = {"message": message}
        if session_id:
            body["session_id"] = session_id
        return self._request("POST", "/chat", "chat", json=body)

    def analyze_image(self, filename: str, content: bytes, mime: str) -> ApiResult:
        return self._request("POST", "/analyze-image", "image",
                             files={"file": (filename, content, mime)})
