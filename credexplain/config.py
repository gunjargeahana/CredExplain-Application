"""Single source of truth for CredExplain: paths, feature order, encodings, labels.

Everything here mirrors the notebook (AIML.ipynb). Do not reorder FEATURE_COLUMNS:
the saved Random Forest reads its inputs by position.
"""
from pathlib import Path

# Paths are relative to the project folder, never to the current working directory.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "credexplain_model.pkl"
COLUMNS_PATH = PROJECT_ROOT / "feature_columns.pkl"
DATA_PATH = PROJECT_ROOT / "data.csv"

# The 14 features, in the exact order the model was trained on.
FEATURE_COLUMNS = (
    "no_of_dependents",
    "education",
    "self_employed",
    "income_annum",
    "loan_amount",
    "loan_term",
    "cibil_score",
    "residential_assets_value",
    "commercial_assets_value",
    "luxury_assets_value",
    "bank_asset_value",
    "total_assets",
    "loan_to_income",
    "loan_to_assets",
)
INPUT_FIELDS = FEATURE_COLUMNS[:11]        # entered by the user
ENGINEERED_FIELDS = FEATURE_COLUMNS[11:]   # calculated automatically
TEXT_INPUTS = ("education", "self_employed")
NUMERIC_INPUTS = tuple(f for f in INPUT_FIELDS if f not in TEXT_INPUTS)
ASSET_FIELDS = (
    "residential_assets_value",
    "commercial_assets_value",
    "luxury_assets_value",
    "bank_asset_value",
)

# Encodings confirmed in the notebook.
EDUCATION_MAP = {"graduate": 1, "not graduate": 0}
SELF_EMPLOYED_MAP = {"yes": 1, "no": 0}

# Class mapping confirmed in the notebook: 1 = Approved, 0 = Rejected.
APPROVED_CLASS = 1
REJECTED_CLASS = 0

# Standard CIBIL score range.
CIBIL_MIN = 300
CIBIL_MAX = 900

FRIENDLY_NAMES = {
    "no_of_dependents": "Number of dependents",
    "education": "Education",
    "self_employed": "Self-employed",
    "income_annum": "Annual income",
    "loan_amount": "Loan amount",
    "loan_term": "Loan term",
    "cibil_score": "Credit score (CIBIL)",
    "residential_assets_value": "Residential assets",
    "commercial_assets_value": "Commercial assets",
    "luxury_assets_value": "Luxury assets",
    "bank_asset_value": "Bank assets",
    "total_assets": "Total assets",
    "loan_to_income": "Loan compared to income",
    "loan_to_assets": "Loan compared to assets",
}


def format_value(feature, value):
    """Turn a stored model value back into something a person can read."""
    if feature == "education":
        return "Graduate" if int(value) == 1 else "Not Graduate"
    if feature == "self_employed":
        return "Yes" if int(value) == 1 else "No"
    if feature in ("loan_to_income", "loan_to_assets"):
        return f"{float(value):.2f}"
    return f"{float(value):,.0f}"
