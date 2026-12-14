"""Loading the saved model, validating inputs, building the 14 features, predicting.

This is the notebook's predict_applicant(), moved into a normal Python module so the
app and the tests can import it. The encodings, formulas and column order are the
ones confirmed in the notebook. Nothing here trains or modifies the model.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import joblib
import pandas as pd

from . import config


class ArtifactError(RuntimeError):
    """The saved model or feature-column file is missing or does not match."""


class ValidationError(ValueError):
    """One or more applicant inputs are invalid. `errors` holds every message."""

    def __init__(self, errors):
        self.errors = list(errors)
        super().__init__("; ".join(self.errors))


@dataclass(frozen=True)
class Artifacts:
    model: object
    columns: list


@dataclass(frozen=True)
class PredictionResult:
    result: str                 # "Approved" or "Rejected"
    approval_probability: float  # probability of class 1, between 0 and 1
    row: pd.DataFrame           # the exact 14-feature row given to the model
    inputs: dict                # cleaned inputs (text already encoded)


def load_artifacts(model_path=None, columns_path=None) -> Artifacts:
    """Load the saved model and feature columns and check they are what we expect."""
    model_path = Path(model_path) if model_path else config.MODEL_PATH
    columns_path = Path(columns_path) if columns_path else config.COLUMNS_PATH

    for path in (model_path, columns_path):
        if not path.exists():
            raise ArtifactError(
                f"Could not find '{path.name}' in {path.parent}. "
                "Keep credexplain_model.pkl and feature_columns.pkl in the project folder."
            )
    try:
        model = joblib.load(model_path)
        columns = list(joblib.load(columns_path))
    except Exception as exc:  # unpickling can fail in many ways
        raise ArtifactError(
            f"The saved files could not be loaded ({type(exc).__name__}: {exc}). "
            "This usually means the installed scikit-learn is a different version from "
            "the one used to save the model."
        ) from exc

    expected = list(config.FEATURE_COLUMNS)
    if columns != expected:
        raise ArtifactError(
            "feature_columns.pkl does not match the 14 expected features in order.\n"
            f"Saved:    {columns}\nExpected: {expected}"
        )
    if not hasattr(model, "predict_proba") or not hasattr(model, "classes_"):
        raise ArtifactError("The saved model is not a classifier that supports predict_proba.")
    if config.APPROVED_CLASS not in list(model.classes_):
        raise ArtifactError(f"The model's classes are {list(model.classes_)}; expected 0 and 1.")
    n_in = getattr(model, "n_features_in_", None)
    if n_in is not None and n_in != len(expected):
        raise ArtifactError(f"The model expects {n_in} features, not {len(expected)}.")
    names = getattr(model, "feature_names_in_", None)
    if names is not None and list(names) != expected:
        raise ArtifactError("The model was trained on different feature names or a different order.")
    return Artifacts(model=model, columns=columns)


def _to_number(value):
    """Return value as a float, or None if it is not a finite number."""
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(number) or math.isinf(number):
        return None
    return number


def validate_inputs(inputs: dict) -> dict:
    """Check the 11 original inputs. Returns cleaned values or raises ValidationError.

    Every problem is collected, so the user sees all of them at once.
    """
    label = config.FRIENDLY_NAMES
    expected = list(config.INPUT_FIELDS)
    errors = [f"{label[n]} is missing." for n in expected if n not in inputs]
    errors += [f"Unexpected input '{n}'." for n in sorted(set(inputs) - set(expected))]
    if errors:
        raise ValidationError(errors)

    cleaned = {}

    for name, mapping, allowed in (
        ("education", config.EDUCATION_MAP, "'Graduate' or 'Not Graduate'"),
        ("self_employed", config.SELF_EMPLOYED_MAP, "'Yes' or 'No'"),
    ):
        key = str(inputs[name]).strip().lower()
        if key in mapping:
            cleaned[name] = mapping[key]
        else:
            errors.append(f"{label[name]} must be {allowed}.")

    numbers = {}
    for name in config.NUMERIC_INPUTS:
        number = _to_number(inputs[name])
        if number is None:
            errors.append(f"{label[name]} must be a valid number.")
        else:
            numbers[name] = number

    def check(name, ok, message):
        if name in numbers and not ok(numbers[name]):
            errors.append(message)

    check("no_of_dependents", lambda x: x >= 0 and x.is_integer(),
          f"{label['no_of_dependents']} must be a whole number, 0 or more.")
    check("income_annum", lambda x: x > 0, f"{label['income_annum']} must be greater than 0.")
    check("loan_amount", lambda x: x > 0, f"{label['loan_amount']} must be greater than 0.")
    check("loan_term", lambda x: x > 0, f"{label['loan_term']} must be greater than 0.")
    check("cibil_score", lambda x: config.CIBIL_MIN <= x <= config.CIBIL_MAX,
          f"{label['cibil_score']} must be between {config.CIBIL_MIN} and {config.CIBIL_MAX}.")
    for name in config.ASSET_FIELDS:
        check(name, lambda x: x >= 0, f"{label[name]} cannot be negative.")

    if all(name in numbers for name in config.ASSET_FIELDS):
        asset_values = [numbers[name] for name in config.ASSET_FIELDS]
        if all(v >= 0 for v in asset_values) and sum(asset_values) == 0:
            errors.append(
                "Total assets are 0, so the loan-to-assets ratio cannot be calculated. "
                "Enter at least one asset value above 0."
            )

    if errors:
        raise ValidationError(errors)

    cleaned.update(numbers)
    cleaned["no_of_dependents"] = int(cleaned["no_of_dependents"])
    return cleaned


def build_feature_row(cleaned: dict) -> pd.DataFrame:
    """Turn validated inputs into the single 14-feature row, in the trained order."""
    total_assets = sum(cleaned[name] for name in config.ASSET_FIELDS)
    if cleaned["income_annum"] <= 0 or total_assets <= 0:
        raise ValueError("income_annum and total assets must be above 0 (validate inputs first).")

    features = dict(cleaned)
    features["total_assets"] = total_assets
    features["loan_to_income"] = cleaned["loan_amount"] / cleaned["income_annum"]
    features["loan_to_assets"] = cleaned["loan_amount"] / total_assets
    return pd.DataFrame([features])[list(config.FEATURE_COLUMNS)]


def predict_applicant(artifacts: Artifacts, **inputs) -> PredictionResult:
    """Validate, build the 14 features, and predict with the saved model."""
    cleaned = validate_inputs(inputs)
    row = build_feature_row(cleaned)[list(artifacts.columns)]

    model = artifacts.model
    label = int(model.predict(row)[0])
    approved_index = list(model.classes_).index(config.APPROVED_CLASS)
    probability = float(model.predict_proba(row)[0, approved_index])

    return PredictionResult(
        result="Approved" if label == config.APPROVED_CLASS else "Rejected",
        approval_probability=probability,
        row=row,
        inputs=cleaned,
    )


def training_ranges(data_path=None) -> dict:
    """Min and max of each numeric input in data.csv, or {} if the file is not there.

    Used only to warn when an entry is outside what the model has seen.
    """
    path = Path(data_path) if data_path else config.DATA_PATH
    if not path.exists():
        return {}
    try:
        data = pd.read_csv(path)
        data.columns = data.columns.str.strip()
        ranges = {}
        for name in config.NUMERIC_INPUTS:
            if name in data.columns:
                values = pd.to_numeric(data[name], errors="coerce").dropna()
                if len(values):
                    ranges[name] = (float(values.min()), float(values.max()))
        return ranges
    except Exception:
        return {}


def range_warnings(cleaned: dict, ranges: dict) -> list:
    """Messages for numeric inputs outside the training data's range."""
    warnings = []
    for name, (low, high) in ranges.items():
        value = cleaned.get(name)
        if value is not None and not low <= value <= high:
            warnings.append(
                f"{config.FRIENDLY_NAMES[name]} ({value:,.0f}) is outside the range in the "
                f"training data ({low:,.0f} to {high:,.0f}). The model has little experience "
                "with values like this, so treat the result with extra caution."
            )
    return warnings
