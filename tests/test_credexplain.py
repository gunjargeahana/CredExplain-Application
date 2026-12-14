"""Automated checks for CredExplain. Run from the project folder with:  pytest -v

If credexplain_model.pkl and feature_columns.pkl are in the project folder, the tests use
YOUR saved model. If they are missing (for example on a machine that only has the code),
a small stand-in model trained on random numbers is used so the code logic can still be
checked. Stand-in results say nothing about your real model, and the test that reproduces
your notebook's 97.5% sample is skipped in that case.
"""
import math

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier

from credexplain import config, history, predictor

# Fictional applicants. None of these is a real person or comes from the dataset.
SAMPLE = dict(
    no_of_dependents=2, education="Graduate", self_employed="No",
    income_annum=6_000_000, loan_amount=15_000_000, loan_term=12, cibil_score=750,
    residential_assets_value=8_000_000, commercial_assets_value=3_000_000,
    luxury_assets_value=10_000_000, bank_asset_value=4_000_000,
)
PROFILES = [
    dict(no_of_dependents=1, education="Graduate", self_employed="No",
         income_annum=9_000_000, loan_amount=12_000_000, loan_term=10, cibil_score=810,
         residential_assets_value=15_000_000, commercial_assets_value=8_000_000,
         luxury_assets_value=20_000_000, bank_asset_value=9_000_000),
    dict(no_of_dependents=4, education="Not Graduate", self_employed="Yes",
         income_annum=3_000_000, loan_amount=9_000_000, loan_term=18, cibil_score=380,
         residential_assets_value=2_000_000, commercial_assets_value=1_000_000,
         luxury_assets_value=3_000_000, bank_asset_value=1_000_000),
    dict(no_of_dependents=3, education="Graduate", self_employed="Yes",
         income_annum=5_000_000, loan_amount=20_000_000, loan_term=14, cibil_score=580,
         residential_assets_value=7_000_000, commercial_assets_value=2_000_000,
         luxury_assets_value=9_000_000, bank_asset_value=3_000_000),
    dict(no_of_dependents=0, education="Not Graduate", self_employed="No",
         income_annum=1_500_000, loan_amount=18_000_000, loan_term=6, cibil_score=720,
         residential_assets_value=1_000_000, commercial_assets_value=0,
         luxury_assets_value=2_000_000, bank_asset_value=500_000),
    dict(no_of_dependents=2, education="Graduate", self_employed="No",
         income_annum=4_500_000, loan_amount=8_000_000, loan_term=8, cibil_score=650,
         residential_assets_value=6_000_000, commercial_assets_value=2_000_000,
         luxury_assets_value=7_000_000, bank_asset_value=3_000_000),
]


def valid():
    return dict(SAMPLE)


def make_standin(tmp_path):
    """A stand-in model trained on random numbers (NOT the real model)."""
    rng = np.random.default_rng(0)
    n = 3000
    df = pd.DataFrame({
        "no_of_dependents": rng.integers(0, 6, n),
        "education": rng.integers(0, 2, n),
        "self_employed": rng.integers(0, 2, n),
        "income_annum": rng.integers(200_000, 10_000_000, n),
        "loan_amount": rng.integers(300_000, 40_000_000, n),
        "loan_term": rng.integers(2, 21, n),
        "cibil_score": rng.integers(300, 901, n),
        "residential_assets_value": rng.integers(0, 30_000_000, n),
        "commercial_assets_value": rng.integers(0, 20_000_000, n),
        "luxury_assets_value": rng.integers(0, 40_000_000, n),
        "bank_asset_value": rng.integers(1, 15_000_000, n),
    })
    df["total_assets"] = df[list(config.ASSET_FIELDS)].sum(axis=1)
    df["loan_to_income"] = df["loan_amount"] / df["income_annum"]
    df["loan_to_assets"] = df["loan_amount"] / df["total_assets"]
    df = df[list(config.FEATURE_COLUMNS)]
    y = (df["cibil_score"] + rng.normal(0, 40, n) >= 600).astype(int)
    model = RandomForestClassifier(n_estimators=60, random_state=0).fit(df, y)
    model_path = tmp_path / "standin_model.pkl"
    columns_path = tmp_path / "standin_columns.pkl"
    joblib.dump(model, model_path)
    joblib.dump(list(df.columns), columns_path)
    return model_path, columns_path


@pytest.fixture(scope="session")
def bundle(tmp_path_factory):
    """(artifacts, using_real_model)"""
    if config.MODEL_PATH.exists() and config.COLUMNS_PATH.exists():
        return predictor.load_artifacts(), True
    model_path, columns_path = make_standin(tmp_path_factory.mktemp("standin"))
    return predictor.load_artifacts(model_path, columns_path), False


@pytest.fixture(scope="session")
def artifacts(bundle):
    return bundle[0]


@pytest.fixture(scope="session")
def shap_explainer(artifacts):
    pytest.importorskip("shap")
    from credexplain import explainer
    return explainer.build_explainer(artifacts.model)


# ---------- 1-2. loading and feature order ----------

def test_feature_constants():
    assert len(config.FEATURE_COLUMNS) == 14 == len(set(config.FEATURE_COLUMNS))
    assert config.INPUT_FIELDS == config.FEATURE_COLUMNS[:11]
    assert config.ENGINEERED_FIELDS == ("total_assets", "loan_to_income", "loan_to_assets")


def test_model_loads_with_correct_columns(artifacts):
    assert artifacts.columns == list(config.FEATURE_COLUMNS)
    assert sorted(artifacts.model.classes_) == [0, 1]


def test_missing_files_raise_clear_error(tmp_path):
    with pytest.raises(predictor.ArtifactError):
        predictor.load_artifacts(tmp_path / "nope.pkl", tmp_path / "nope2.pkl")


def test_wrong_column_order_is_rejected(tmp_path, artifacts):
    model_path = tmp_path / "m.pkl"
    columns_path = tmp_path / "c.pkl"
    joblib.dump(artifacts.model, model_path)
    joblib.dump(list(reversed(artifacts.columns)), columns_path)
    with pytest.raises(predictor.ArtifactError):
        predictor.load_artifacts(model_path, columns_path)


def test_row_has_14_features_in_saved_order(artifacts):
    row = predictor.build_feature_row(predictor.validate_inputs(valid()))
    assert row.shape == (1, 14)
    assert list(row.columns) == artifacts.columns
    assert not row.isnull().any().any()


# ---------- 3-4. encoding and engineered features ----------

@pytest.mark.parametrize("text,code", [("Graduate", 1), (" graduate ", 1), ("NOT GRADUATE", 0)])
def test_education_encoding(text, code):
    data = valid()
    data["education"] = text
    assert predictor.validate_inputs(data)["education"] == code


@pytest.mark.parametrize("text,code", [("Yes", 1), (" no", 0)])
def test_self_employed_encoding(text, code):
    data = valid()
    data["self_employed"] = text
    assert predictor.validate_inputs(data)["self_employed"] == code


def test_engineered_features_match_hand_calculation():
    row = predictor.build_feature_row(predictor.validate_inputs(valid()))
    # assets 8M + 3M + 10M + 4M = 25M ; loan 15M ; income 6M
    assert row["total_assets"].iloc[0] == 25_000_000
    assert row["loan_to_income"].iloc[0] == pytest.approx(2.5)
    assert row["loan_to_assets"].iloc[0] == pytest.approx(0.6)


# ---------- 5-8. predictions ----------

@pytest.mark.parametrize("profile", PROFILES)
def test_prediction_is_valid(artifacts, profile):
    out = predictor.predict_applicant(artifacts, **profile)
    assert out.result in ("Approved", "Rejected")
    assert 0.0 <= out.approval_probability <= 1.0
    assert (out.result == "Approved") == (out.approval_probability > 0.5)
    assert out.row.shape == (1, 14)


def test_both_outcomes_occur_across_varied_applicants(artifacts):
    # Nothing is forced: this only checks the five varied profiles are not all alike.
    results = {predictor.predict_applicant(artifacts, **p).result for p in PROFILES}
    assert results == {"Approved", "Rejected"}


def test_notebook_sample_is_reproduced(bundle):
    artifacts, real = bundle
    if not real:
        pytest.skip("needs your real saved model (notebook reported 97.5% for this sample)")
    out = predictor.predict_applicant(artifacts, **SAMPLE)
    assert out.result == "Approved"
    assert out.approval_probability == pytest.approx(0.975, abs=0.0006)


# ---------- 11. invalid input handling ----------

@pytest.mark.parametrize("field,bad", [
    ("income_annum", 0), ("income_annum", -5), ("loan_amount", 0), ("loan_amount", -1),
    ("loan_term", 0), ("cibil_score", 299), ("cibil_score", 901),
    ("no_of_dependents", -1), ("no_of_dependents", 1.5),
    ("residential_assets_value", -1), ("bank_asset_value", -100),
    ("education", "College"), ("self_employed", "Maybe"),
    ("income_annum", float("nan")), ("loan_amount", float("inf")),
    ("loan_term", "twelve"), ("cibil_score", None), ("income_annum", True),
])
def test_invalid_inputs_are_rejected(field, bad):
    data = valid()
    data[field] = bad
    with pytest.raises(predictor.ValidationError):
        predictor.validate_inputs(data)


def test_zero_total_assets_is_a_clean_error_not_a_crash():
    data = valid()
    for name in config.ASSET_FIELDS:
        data[name] = 0
    with pytest.raises(predictor.ValidationError) as err:
        predictor.validate_inputs(data)
    assert "Total assets" in str(err.value)


def test_zero_income_does_not_divide_by_zero(artifacts):
    data = valid()
    data["income_annum"] = 0
    with pytest.raises(predictor.ValidationError):
        predictor.predict_applicant(artifacts, **data)


def test_missing_and_unexpected_fields():
    data = valid()
    del data["loan_term"]
    with pytest.raises(predictor.ValidationError):
        predictor.validate_inputs(data)
    data = valid()
    data["extra"] = 1
    with pytest.raises(predictor.ValidationError):
        predictor.validate_inputs(data)


def test_all_problems_are_reported_together():
    data = valid()
    data.update(income_annum=0, loan_amount=-1, cibil_score=100)
    with pytest.raises(predictor.ValidationError) as err:
        predictor.validate_inputs(data)
    assert len(err.value.errors) == 3


# ---------- range warnings ----------

def test_training_ranges_and_warnings(tmp_path):
    csv = tmp_path / "data.csv"
    csv.write_text(" income_annum, cibil_score\n1000,300\n5000,900\n")
    ranges = predictor.training_ranges(csv)
    assert ranges["income_annum"] == (1000.0, 5000.0)
    warnings = predictor.range_warnings({"income_annum": 9000, "cibil_score": 500}, ranges)
    assert len(warnings) == 1 and "Annual income" in warnings[0]
    assert predictor.training_ranges(tmp_path / "missing.csv") == {}


# ---------- 12. assessment history ----------

def test_history_add_number_and_clear():
    items = history.clear()
    items = history.add_assessment(items, "Approved", 0.975)
    items = history.add_assessment(items, "Rejected", 0.12)
    table = history.to_table(items)
    assert list(table.index) == [1, 2]
    assert list(table["Prediction"]) == ["Approved", "Rejected"]
    assert list(table["Approval probability"]) == ["97.5%", "12.0%"]
    assert list(table.columns) == ["Prediction", "Approval probability", "Date and time"]
    assert history.clear() == []


def test_history_stores_no_applicant_details():
    items = history.add_assessment([], "Approved", 0.9)
    assert set(items[0]) == {"number", "prediction", "probability", "time"}


# ---------- 9-10. SHAP (needs the shap package) ----------

@pytest.mark.parametrize("profile", PROFILES)
def test_shap_values_add_up_to_probability(artifacts, shap_explainer, profile):
    from credexplain import explainer
    prediction = predictor.predict_applicant(artifacts, **profile)
    result = explainer.explain_prediction(shap_explainer, artifacts, prediction)
    assert math.isclose(result.base_value + result.contributions.sum(),
                        prediction.approval_probability, abs_tol=1e-6)
    assert len(result.contributions) == 14


def test_top_five_are_the_biggest_pushes(artifacts, shap_explainer):
    from credexplain import explainer
    prediction = predictor.predict_applicant(artifacts, **SAMPLE)
    result = explainer.explain_prediction(shap_explainer, artifacts, prediction)
    table = result.top_factors
    assert len(table) == 5
    sizes = [abs(result.contributions[i]) for i in result.top_indices]
    assert sizes == sorted(sizes, reverse=True)
    assert min(sizes) >= max(abs(c) for i, c in enumerate(result.contributions)
                             if i not in result.top_indices) - 1e-12
    for position, i in enumerate(result.top_indices):
        expected = "Approval" if result.contributions[i] > 0 else "Rejection"
        assert table["Supports"].iloc[position] == expected
    assert "do not show what causes" in result.summary


def test_waterfall_figure_is_created(artifacts, shap_explainer):
    import matplotlib.pyplot as plt
    from credexplain import explainer
    prediction = predictor.predict_applicant(artifacts, **SAMPLE)
    result = explainer.explain_prediction(shap_explainer, artifacts, prediction)
    figure = explainer.waterfall_figure(result)
    assert figure is not None and len(figure.axes) >= 1
    plt.close(figure)
