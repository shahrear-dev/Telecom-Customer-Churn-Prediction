"""ML handoff for the three-field calculator. No UI, logging or automatic offers."""
from hashlib import sha256
from io import BytesIO
from math import isfinite
from numbers import Integral, Real
from pathlib import Path

import joblib
import pandas as pd

CONTRACTS = ("Month-to-month", "One year", "Two year")
FIELDS = ["Contract", "tenure", "MonthlyCharges"]


def load_model(path, trusted_sha256):
    """Only use a trusted model and digest from the reviewed training run."""
    payload = Path(path).read_bytes()
    if sha256(payload).hexdigest() != trusted_sha256:
        raise ValueError("Model checksum mismatch. Check the trusted training run.")
    model = joblib.load(BytesIO(payload))
    if list(model.feature_names_in_) != FIELDS or list(model.classes_) != [0, 1]:
        raise ValueError("Unexpected model inputs or churn labels.")
    threshold = model.named_steps["classifier"].threshold
    if not 0 < threshold < 0.60:
        raise ValueError("Review risk bands for this model before using it.")
    return model


def risk_band(probability, threshold):
    """The high-risk boundary is a proposed business rule for this pilot."""
    if not 0 < threshold < 0.60 or not 0 <= probability <= 1:
        raise ValueError("Invalid probability or incompatible risk threshold.")
    if probability >= 0.60:
        return "High"
    return "Medium" if probability >= threshold else "Low"


def score_customer(model, contract, tenure, monthly_charges):
    """Validate one record within the observed training ranges."""
    if contract not in CONTRACTS:
        raise ValueError("Choose a supported contract.")
    if isinstance(tenure, bool) or not isinstance(tenure, Integral) or not 0 <= tenure <= 72:
        raise ValueError("Tenure must be a whole number from 0 to 72 months.")
    if (isinstance(monthly_charges, bool) or not isinstance(monthly_charges, Real)
            or not isfinite(monthly_charges) or not 18.25 <= monthly_charges <= 118.75):
        raise ValueError("Enter a monthly bill from 18.25 to 118.75 in sample units.")
    row = pd.DataFrame([[contract, tenure, monthly_charges]], columns=FIELDS)
    pos = list(model.classes_).index(1)
    prob = float(model.predict_proba(row)[0, pos])
    cutoff = model.named_steps["classifier"].threshold
    return {"probability": prob, "risk": risk_band(prob, cutoff),
            "flagged": bool(prob >= cutoff)}
