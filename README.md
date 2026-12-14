# CredExplain – Explainable AI Credit Risk Assessment

CredExplain predicts whether a loan application is likely to be **Approved** or **Rejected** and
explains **why**, using SHAP. It is an educational decision-support prototype, **not** a lending
authority and not validated for real decisions.

## Problem and objective

Many credit models return an answer with no reasons. The objective is to pair each prediction with
a clear breakdown of the factors that pushed the model toward approval or rejection.

## Features

- Applicant form with the 11 original inputs; the 3 engineered features are calculated automatically.
- Prediction (Approved / Rejected) and approval probability from the saved Random Forest.
- Top five influential factors, each with the applicant's value, SHAP contribution and direction.
- SHAP waterfall chart and a plain-language summary.
- Input validation, including safe handling of zero income and zero total assets.
- Session-only assessment history (number, prediction, probability, time; no applicant details).

## Technologies

Python, Streamlit, pandas, NumPy, scikit-learn, SHAP, Matplotlib, Joblib.

## Dataset

[Loan Approval Prediction Dataset](https://www.kaggle.com/datasets/architsharma01/loan-approval-prediction-dataset)
(Kaggle): 4,269 applicants, 13 columns. The target `loan_status` is encoded **Approved = 1,
Rejected = 0**. `education`: Graduate = 1, Not Graduate = 0. `self_employed`: Yes = 1, No = 0.

## Model features (14, in this exact order)

`no_of_dependents`, `education`, `self_employed`, `income_annum`, `loan_amount`, `loan_term`,
`cibil_score`, `residential_assets_value`, `commercial_assets_value`, `luxury_assets_value`,
`bank_asset_value`, `total_assets`, `loan_to_income`, `loan_to_assets`

- `total_assets` = residential + commercial + luxury + bank assets
- `loan_to_income` = `loan_amount / income_annum`
- `loan_to_assets` = `loan_amount / total_assets`

## Machine learning workflow

Load data, explore (EDA), clean and encode, engineer features, split 80/20 (`random_state=42`,
stratified), train Logistic Regression (baseline) and Random Forest, evaluate, save the model and
column list with Joblib, then explain predictions with SHAP. The full record is in `AIML.ipynb`.

## SHAP

SHAP splits one prediction into a contribution from each feature. Starting from the model's
average approval probability, the contributions add up to the probability shown for the
applicant. The app checks this for every assessment and refuses to show an explanation that does
not add up. SHAP shows how the model used the inputs; it does not establish real-world causation.

## Project structure

```
aim-colab/
├── AIML.ipynb                 existing notebook (unchanged)
├── data.csv                   existing dataset (unchanged)
├── credexplain_model.pkl      existing saved Random Forest (unchanged)
├── feature_columns.pkl        existing saved column order (unchanged)
├── app.py                     Streamlit app
├── credexplain/
│   ├── config.py              paths, feature order, encodings, labels
│   ├── predictor.py           load model, validate, build 14 features, predict
│   ├── explainer.py           SHAP values, top five factors, summary, waterfall
│   ├── history.py             session history helpers
│   └── styles.py              colours and CSS
├── tests/test_credexplain.py  automated tests
├── .streamlit/config.toml     light theme
├── requirements.txt
├── .gitignore
└── README.md
```

## Install

```bash
cd ~/Documents/projects/aim-colab
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`credexplain_model.pkl` must be loaded with the **same scikit-learn version that saved it**. Check
it where you trained (`pip3 show scikit-learn`) and pin that version in `requirements.txt`.

## Run

```bash
streamlit run app.py
```

Open the address it prints, normally http://localhost:8501.

## Test

```bash
pytest -v
```

With your real model files present, the tests use them. Without them, a stand-in model trained on
random numbers is used and the SHAP and "97.5% sample" tests that need the real model or `shap` are
skipped.

## Limitations

- Educational prototype; not for decisions about real people.
- The data records past **approval decisions**, not repayment, so the model learns those decisions,
  including any bias in them.
- The notebook reports about 99.9% test accuracy. Real credit models rarely do this well. In this
  dataset `cibil_score` carried about 79% of the Random Forest's feature importance, which is
  consistent with approvals following a simple credit-score pattern. Treat the accuracy as a
  property of this dataset, not as real-world performance. A read-only check for duplicates between
  training and test data, cross-validated accuracy and a credit-score-only baseline is part of the
  project review; record its results here once run.
- Correlated inputs (individual assets and total assets) can share SHAP credit.
- One dataset from one source; the units of `loan_term` follow the dataset.

## Future scope

Train on repayment outcomes, test on other lenders' data, check fairness across groups, add
counterfactual advice, and add an access-controlled audit log.

## Screenshots

None yet. Run the app and add them under a `screenshots/` folder.

## Updating GitHub

```bash
git add .
git commit -m "Add Streamlit app, tests and documentation"
git push
```
