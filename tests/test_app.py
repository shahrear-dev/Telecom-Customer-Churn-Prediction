"""Exercise the Streamlit UI against the verified pipeline, without retraining."""
import math
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd
from streamlit.testing.v1 import AppTest

import churn_inference as inference

ROOT = Path(__file__).resolve().parents[1]
CASES = (
    ("Month-to-month", 6, 79.05, "61.49%", "High", "Up to 10%", "Call first"),
    ("One year", 22, 100.05, "36.53%", "Medium", "Up to 5%", "Check in"),
    ("Two year", 70, 77.30, "1.91%", "Low", "No discount", "Continue regular support"),
)


def start(root=ROOT):
    return AppTest.from_file(str(root / "app.py"), default_timeout=20).run()


def submit(app, contract, months, bill):
    app.selectbox[0].select(contract)
    app.slider[0].set_value(months)
    app.number_input[0].set_value(bill)
    app.button[0].click().run()


def markup(app):
    return "\n".join(element.proto.body for element in app.get("html"))


class Calculator(unittest.TestCase):
    def test_historical_cases_and_repeat_submission(self):
        app = start()
        self.assertFalse(app.exception or app.error)
        self.assertEqual(app.selectbox[0].options, list(inference.CONTRACTS))
        self.assertNotIn('class="score"', markup(app))
        for contract, months, bill, score, band, offer, action in (*CASES, CASES[0]):
            with self.subTest(contract=contract):
                submit(app, contract, months, bill)
                self.assertFalse(app.exception or app.error)
                html = markup(app)
                for value in (score, band + " risk", offer, action, 'class="pointer"'):
                    self.assertIn(value, html)
                self.assertEqual(html.count('class="score"'), 1)

    def test_presets_and_reset(self):
        app = start()
        for index in (1, 2, 0):
            app.button[index + 2].click().run()
            self.assertEqual((app.selectbox[0].value, app.slider[0].value,
                              app.number_input[0].value), CASES[index][:3])
            self.assertNotIn('class="score"', markup(app))
        submit(app, *CASES[1][:3])
        app.button[1].click().run()
        self.assertEqual((app.selectbox[0].value, app.slider[0].value,
                          app.number_input[0].value), CASES[0][:3])
        self.assertNotIn('class="score"', markup(app))
        self.assertFalse(app.error or app.exception or app.warning)

    def test_input_limits(self):
        app = start()
        for months, bill in ((0, 18.25), (72, 118.75)):
            submit(app, "One year", months, bill)
            self.assertFalse(app.error or app.exception)
            self.assertIn('class="score"', markup(app))

    def test_invalid_bill_clears_previous_score(self):
        app = start()
        submit(app, *CASES[0][:3])
        with patch.object(inference, "score_customer") as score:
            for value in (18.24, 118.76, 79.055, None):
                with self.subTest(value=value):
                    submit(app, "One year", 22, value)
                    self.assertTrue(app.error)
                    self.assertFalse(app.exception)
                    self.assertNotIn('class="score"', markup(app))
            score.assert_not_called()

    def test_model_missing_corrupted_or_incompatible(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            shutil.copy(ROOT / "app.py", root)
            (root / "app").mkdir()
            shutil.copy(ROOT / "app" / "style.css", root / "app")
            (root / "models").mkdir()
            path = root / "models" / "best_model.pkl"
            app = start(root)
            self.assertIn("missing", app.error[0].value)
            self.assertFalse(app.button or app.exception)
            path.write_bytes(b"invalid")
            with patch.object(inference.joblib, "load") as deserialize:
                app.run()
                deserialize.assert_not_called()
            self.assertIn("checksum", app.error[0].value)
            self.assertFalse(app.button or app.exception)
            with patch.object(inference, "load_model", side_effect=ImportError("private detail")):
                app.run()
            self.assertIn("package versions", app.error[0].value)
            self.assertNotIn("private detail", app.error[0].value)
            self.assertFalse(app.button or app.exception)

    def test_prediction_failure_is_safe(self):
        app = start()
        with patch.object(inference, "score_customer", side_effect=RuntimeError("private detail")):
            submit(app, *CASES[1][:3])
        self.assertIn("Prediction unavailable", app.error[0].value)
        self.assertNotIn("private detail", app.error[0].value)
        self.assertFalse(app.exception)
        self.assertNotIn('class="score"', markup(app))

    def test_pipeline_class_order_and_unrounded_boundaries(self):
        model = inference.load_model(
            ROOT / "models" / "best_model.pkl",
            "c9e165004b3088530b1f763bd5826bf51f2dc6ab0079cd172dabfffadb788da1",
        )
        self.assertEqual(list(model.classes_), [0, 1])
        cutoff = model.named_steps["classifier"].threshold
        self.assertAlmostEqual(cutoff, 0.28582840258868797, places=14)
        for p, expected in ((math.nextafter(cutoff, 0), "Low"), (cutoff, "Medium"),
                            (math.nextafter(0.60, 0), "Medium"), (0.60, "High")):
            self.assertEqual(inference.risk_band(p, cutoff), expected)
        for case in CASES:
            row = pd.DataFrame([case[:3]], columns=inference.FIELDS)
            result = inference.score_customer(model, *case[:3])
            self.assertEqual(result["probability"], model.predict_proba(row)[0, 1])
            self.assertEqual(result["flagged"], bool(model.predict(row)[0]))


if __name__ == "__main__":
    unittest.main()
