import ast
import unittest
from pathlib import Path

from app.utils import data as D
from app.utils.payload import PREDICT_FIELDS, build_predict_payload

ROOT = Path(__file__).resolve().parents[1]


class DataTests(unittest.TestCase):
    def setUp(self):
        self.L, self.B = D.load_listings(), D.load_benchmarks()

    def test_shapes_match_inspection_notes(self):
        self.assertEqual(self.L.shape[0], 1000); self.assertEqual(self.B.shape, (97, 10))

    def test_summary(self):
        s = D.dataset_summary(self.L, self.B)
        self.assertEqual(s["n_listings"], 1000)
        self.assertEqual(s["n_compound_benchmarks"] + s["n_city_benchmarks"], 97)
        self.assertEqual(s["n_with_price"], 996)

    def test_payment_group_merges_variants(self):
        self.assertNotIn("Installment", set(self.L["paymentGroup"].dropna()))
        self.assertEqual(int(self.L["paymentGroup"].notna().sum()), int(self.L["paymentMethod"].notna().sum()))

    def test_filter(self):
        f = D.filter_listings(self.L, cities=["Alexandria"], types=["Villa"])
        self.assertTrue((f["city"] == "Alexandria").all() and (f["propertyType"] == "Villa").all())
        self.assertEqual(len(D.filter_listings(self.L, text="zzzz-no-match")), 0)
        self.assertGreater(len(D.filter_listings(self.L, text="madinaty")), 0)

    def test_aggregations_run(self):
        for fn in (D.city_stats, D.type_stats, D.payment_summary, D.installment_by_city, D.developer_stats):
            self.assertFalse(fn(self.L).empty, fn.__name__)

    def test_benchmark_lookup(self):
        self.assertEqual(D.find_benchmark(self.B, "madinaty")["compoundName"], "Madinaty")
        self.assertIsNone(D.find_benchmark(self.B, "Non-Compound"))
        self.assertIsNone(D.find_benchmark(self.B, "No Such Compound"))


class PayloadTests(unittest.TestCase):
    def test_fields_match_backend_pydantic_model(self):
        tree = ast.parse((ROOT / "api" / "main.py").read_text(encoding="utf-8"))
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "PropertyInput")
        fields = [n.target.id for n in cls.body if isinstance(n, ast.AnnAssign)]
        self.assertEqual(set(fields), set(PREDICT_FIELDS))
        p = build_predict_payload(ptype="Apartment", governorate="Cairo", city="New Cairo City", district="d",
                                  compound="c", size_sqm=160, bedrooms=3, bathrooms=2, maid=0, finishing="Fully Finished",
                                  pool=0, garden=0, sea_view=0, payment="Installments")
        self.assertEqual(set(p), set(fields))
        self.assertIs(p["has_pool"], False); self.assertIsInstance(p["size_sqm"], float)

    def test_metadata_feature_columns_match(self):
        import json
        meta = json.loads((ROOT / "models" / "model_metadata.json").read_text(encoding="utf-8"))
        self.assertEqual(set(meta["feature_columns"]), set(PREDICT_FIELDS))


if __name__ == "__main__":
    unittest.main()
