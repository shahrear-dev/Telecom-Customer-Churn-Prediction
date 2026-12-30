"""Run from the repository root with python -m unittest discover -s tests -v."""
from pathlib import Path
import unittest

from churn_inference import load_model, risk_band, score_customer

MODEL = Path(__file__).resolve().parents[1] / "models" / "best_model.pkl"
DIGEST = "c9e165004b3088530b1f763bd5826bf51f2dc6ab0079cd172dabfffadb788da1"


class Validation(unittest.TestCase):
    def test_risk_boundaries(self):
        for score, band in [(0, "Low"), (.29, "Low"), (.3, "Medium"),
                            (.59999, "Medium"), (.6, "High"), (1, "High")]:
            with self.subTest(score=score):
                self.assertEqual(risk_band(score, .3), band)
        for invalid in [-.01, 1.01, float("nan")]:
            with self.assertRaises(ValueError):
                risk_band(invalid, .3)

    def test_inputs_rejected_before_prediction(self):
        for bad in [("Monthly", 6, 80), ("One year", -1, 80), ("One year", 73, 80),
                    ("Two year", 2.5, 80), ("Two year", True, 80), ("One year", 6, None),
                    ("One year", 6, float("nan")), ("One year", 6, 119), ("One year", 6, 0)]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                score_customer(None, *bad)

    def test_missing_artifact(self):
        with self.assertRaises(FileNotFoundError):
            load_model(MODEL.parent / "no-such-test-file.pkl", DIGEST)

    def test_untrusted_artifact(self):
        with self.assertRaisesRegex(ValueError, "checksum"):
            load_model(__file__, DIGEST)

    @unittest.skipUnless(MODEL.is_file(), "Get the reviewed model for the integration test")
    def test_three_held_out_scenarios(self):
        model = load_model(MODEL, DIGEST)
        for contract, months, bill, expected, band in [
            ("Month-to-month", 6, 79.05, .614896, "High"),
            ("One year", 22, 100.05, .365288, "Medium"),
            ("Two year", 70, 77.30, .019134, "Low"),
        ]:
            with self.subTest(contract=contract):
                result = score_customer(model, contract, months, bill)
                self.assertAlmostEqual(result["probability"], expected, delta=1e-6)
                self.assertEqual(result["risk"], band)
                self.assertEqual(result["flagged"], band != "Low")
