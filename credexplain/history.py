"""Session assessment history.

Only the assessment number, the prediction, the probability and the time are kept.
Applicant details are deliberately not stored here.
"""
from __future__ import annotations

from datetime import datetime

import pandas as pd

COLUMNS = ["Assessment", "Prediction", "Approval probability", "Date and time"]


def add_assessment(history: list, result: str, probability: float, when: datetime | None = None) -> list:
    """Return a new history list with one more entry."""
    when = when or datetime.now()
    number = history[-1]["number"] + 1 if history else 1
    entry = {
        "number": number,
        "prediction": result,
        "probability": float(probability),
        "time": when.strftime("%d %b %Y, %H:%M:%S"),
    }
    return [*history, entry]


def clear() -> list:
    return []


def to_table(history: list) -> pd.DataFrame:
    rows = [
        (e["number"], e["prediction"], f"{e['probability'] * 100:.1f}%", e["time"])
        for e in history
    ]
    return pd.DataFrame(rows, columns=COLUMNS).set_index("Assessment")
