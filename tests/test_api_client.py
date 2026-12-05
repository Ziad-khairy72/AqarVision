import json
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest.mock import patch

from app.api_client import AqarVisionClient


class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def _send(self, code, body, raw=False):
        data = body if raw else json.dumps(body).encode()
        self.send_response(code); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)

    def do_GET(self):
        if self.path == "/health": return self._send(200, {"status": "healthy"})
        if self.path == "/": return self._send(200, {"status": "running", "service": "AqarVision API"})
        if self.path == "/metadata": return self._send(200, {"types": ["Apartment"]})
        self._send(404, {"detail": "Not Found"})

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0)); body = self.rfile.read(n)
        if self.path == "/predict":
            p = json.loads(body)
            if p.get("size_sqm", 1) <= 0:
                return self._send(422, {"detail": [{"loc": ["body", "size_sqm"], "msg": "Input should be greater than 0"}]})
            return self._send(200, {"echo": p})
        if self.path == "/chat":
            p = json.loads(body); return self._send(200, {"session_id": p.get("session_id", "new"), "reply": "hi", "status": "success"})
        if self.path == "/analyze-image":
            ct = self.headers.get("Content-Type", "")
            assert ct.startswith("multipart/form-data") and b'name="file"' in body
            if b"missing" in body: return self._send(503, {"detail": "Image analysis model is not available."})
            if b"huge" in body: return self._send(413, {"detail": "Image too large. Maximum allowed size is 5MB."})
            if b"bad" in body: return self._send(200, b"<html>", raw=True)
            return self._send(200, {"room_type": "kitchen"})
        self._send(404, {"detail": "Not Found"})


class ApiClientTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = HTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        cls.c = AqarVisionClient(f"http://127.0.0.1:{cls.srv.server_port}/")

    @classmethod
    def tearDownClass(cls): cls.srv.shutdown()

    def test_health_root_metadata(self):
        self.assertEqual(self.c.health().data, {"status": "healthy"})
        self.assertEqual(self.c.root().data["service"], "AqarVision API")
        self.assertTrue(self.c.metadata().ok)

    def test_predict_sends_json_body_unchanged(self):
        payload = {"type": "Apartment", "size_sqm": 160.0, "has_pool": False}
        r = self.c.predict(payload)
        self.assertTrue(r.ok); self.assertEqual(r.data["echo"], payload)

    def test_validation_error_is_readable(self):
        r = self.c.predict({"size_sqm": 0})
        self.assertFalse(r.ok); self.assertEqual(r.status_code, 422)
        self.assertIn("size_sqm", r.message); self.assertIn("greater than 0", r.message)

    def test_chat_keeps_session(self):
        self.assertEqual(self.c.chat("hello", "abc").data["session_id"], "abc")

    def test_image_ok_and_errors(self):
        self.assertTrue(self.c.analyze_image("a.jpg", b"fine", "image/jpeg").ok)
        r = self.c.analyze_image("a.jpg", b"missing", "image/jpeg")
        self.assertEqual((r.ok, r.status_code), (False, 503)); self.assertIn("not available", r.message)
        self.assertEqual(self.c.analyze_image("a.jpg", b"huge", "image/jpeg").status_code, 413)
        r = self.c.analyze_image("a.jpg", b"bad", "image/jpeg")
        self.assertEqual(r.error_kind, "invalid_response")

    def test_404(self):
        r = AqarVisionClient(self.c.base_url).root()  # sanity
        self.assertTrue(r.ok)
        self.assertEqual(self.c._request("GET", "/nope", "health").status_code, 404)

    def test_connection_refused(self):
        r = AqarVisionClient("http://127.0.0.1:9").health()
        self.assertFalse(r.ok); self.assertEqual(r.error_kind, "connection"); self.assertIn("unreachable", r.message)

    def test_read_timeout(self):
        import requests
        from app import api_client
        with patch.dict(api_client.TIMEOUTS, {"health": (1, 0.2)}):
            with patch.object(self.c._session, "request", side_effect=requests.exceptions.ReadTimeout()):
                r = self.c.health()
        self.assertEqual(r.error_kind, "timeout")


if __name__ == "__main__":
    unittest.main()
