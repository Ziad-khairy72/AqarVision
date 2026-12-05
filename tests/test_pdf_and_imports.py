import importlib
import io
import unittest

from PIL import Image

from app.utils.pdf_report import build_report

INPUTS = {"type": "Apartment", "governorate": "Cairo", "city": "New Cairo City", "district": "The 5th Settlement",
          "compound": "Madinaty", "size_sqm": 160.0, "bedrooms_num": 3, "bathrooms_num": 2, "has_maid_room": False,
          "finishing": "Fully Finished", "has_pool": False, "has_garden": True, "sea_view": False,
          "payment_method": "Installments"}
RESULT = {"predicted_price_egp": 12500000.0, "price_range_egp": {"min_egp": 7425000.0, "max_egp": 19901250.0},
          "price_per_sqm_egp": 78125.0, "model_used": "XGBoost_Regressor"}
META = {"best_model": "XGBoost_Regressor", "test_r2_score": 0.7589, "test_mape_percent": 37.98,
        "test_medae_egp": 2345187.12, "range_ratio_low": 0.594, "range_ratio_high": 1.5921}
BENCH = {"compoundName": "Madinaty", "developerName": "Talaat Moustafa Group (TMG)", "listingCount": 48,
         "medianPricePerSqmEgp": 63435, "avgPricePerSqmEgp": 76657}


class PdfTests(unittest.TestCase):
    def test_full_report(self):
        b = build_report(inputs=INPUTS, result=RESULT, model_meta=META, benchmark=BENCH, client_name="Test", reference="R1")
        self.assertTrue(b.startswith(b"%PDF")); self.assertGreater(len(b), 2000)

    def test_without_benchmark_or_meta(self):
        b = build_report(inputs=INPUTS, result=RESULT)
        self.assertTrue(b.startswith(b"%PDF"))

    def test_nan_developer_does_not_crash(self):
        bench = dict(BENCH, developerName=float("nan"))
        self.assertTrue(build_report(inputs=INPUTS, result=RESULT, model_meta=META, benchmark=bench).startswith(b"%PDF"))


class ImportSmoke(unittest.TestCase):
    def test_all_modules_import(self):
        for m in ("app.config", "app.api_client", "app.utils.data", "app.utils.format", "app.utils.i18n",
                  "app.utils.payload", "app.utils.state", "app.components.ui", "app.components.charts",
                  "app.pages.dashboard", "app.pages.predictor", "app.pages.chatbot", "app.pages.vision",
                  "app.pages.explorer", "app.pages.report"):
            importlib.import_module(m)

    def test_upload_validation(self):
        from app.pages.vision import validate_upload
        buf = io.BytesIO(); Image.new("RGB", (8, 8), "red").save(buf, "PNG"); png = buf.getvalue()
        self.assertTrue(validate_upload("a.png", png)[0])
        self.assertEqual(validate_upload("a.png", png)[2], "image/png")
        self.assertFalse(validate_upload("a.gif", png)[0])
        self.assertFalse(validate_upload("a.png", b"")[0])
        self.assertFalse(validate_upload("a.png", b"not an image")[0])
        self.assertFalse(validate_upload("a.png", png + b"\0" * (5 * 1024 * 1024))[0])

    def test_i18n_keys_in_sync(self):
        from app.utils.i18n import T
        self.assertEqual(set(T["en"]), set(T["ar"]))


if __name__ == "__main__":
    unittest.main()
