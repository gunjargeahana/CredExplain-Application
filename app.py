"""CredExplain: Explainable AI Credit Risk Assessment.

Run from the project folder with:  streamlit run app.py
"""
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from credexplain import config, explainer, history, predictor, styles

st.set_page_config(page_title="CredExplain", page_icon="🏦", layout="wide")

PAGES = ["Dashboard", "New Assessment", "Assessment History", "About CredExplain"]


# ---------- loading (done once, then cached) ----------

@st.cache_resource(show_spinner="Loading the saved model and SHAP explainer...")
def load_bundle():
    artifacts = predictor.load_artifacts()
    return artifacts, explainer.build_explainer(artifacts.model)


@st.cache_data
def load_ranges():
    return predictor.training_ranges()


# ---------- button callbacks ----------

def start_assessment():
    st.session_state["page"] = "New Assessment"


def clear_history():
    st.session_state["history"] = history.clear()
    st.session_state["last"] = None


# ---------- pages ----------

def page_dashboard():
    st.markdown(
        styles.hero_html(
            "CredExplain – Explainable AI Credit Risk Assessment",
            "Enter a loan applicant's details and CredExplain predicts whether the application "
            "is likely to be approved, then shows which details pushed the model toward "
            "approval or rejection.",
        ),
        unsafe_allow_html=True,
    )
    st.button("Start a new assessment", type="primary", on_click=start_assessment)
    st.write("")

    cards = [
        ("Model", "Random Forest", "Trained on past loan decisions, loaded from the saved file."),
        ("Inputs", "11 entered + 3 calculated", "The three ratios are worked out for you."),
        ("Explanations", "SHAP", "A per-applicant breakdown of what moved the prediction."),
        ("Status", "Educational prototype", "Not a lending authority."),
    ]
    for column, (label, value, note) in zip(st.columns(4), cards):
        column.markdown(styles.card_html(label, value, note), unsafe_allow_html=True)

    st.write("")
    st.subheader("What CredExplain does")
    a, b, c = st.columns(3)
    a.markdown("**1. Collects the details**  \nPersonal, income, loan and asset information in one form.")
    b.markdown("**2. Predicts**  \nThe saved Random Forest gives Approved or Rejected and an approval probability.")
    c.markdown("**3. Explains**  \nSHAP lists the five most influential factors and draws a waterfall chart.")
    st.caption(
        "The probability is the model's estimate based on patterns in its training data. "
        "It is not a guarantee of any real loan decision."
    )


def page_assessment(artifacts, shap_explainer):
    st.title("New applicant assessment")
    st.caption("The form is pre-filled with example values. Replace them with the applicant's details.")

    with st.form("applicant_form"):
        st.subheader("Applicant")
        c1, c2, c3 = st.columns(3)
        dependents = c1.number_input("Number of dependents", min_value=0, step=1, value=2)
        education = c2.selectbox("Education", ["Graduate", "Not Graduate"])
        self_employed = c3.selectbox("Self-employed", ["No", "Yes"])

        st.subheader("Income and credit")
        c1, c2 = st.columns(2)
        income = c1.number_input(
            "Annual income", min_value=0, step=100000, value=6000000,
            help="Must be greater than 0. Use the same currency as the training data.",
        )
        cibil = c2.number_input(
            "CIBIL score", min_value=config.CIBIL_MIN, max_value=config.CIBIL_MAX, step=1, value=750,
            help=f"Credit score, {config.CIBIL_MIN} to {config.CIBIL_MAX}.",
        )

        st.subheader("Loan requested")
        c1, c2 = st.columns(2)
        loan_amount = c1.number_input("Loan amount", min_value=0, step=100000, value=15000000,
                                      help="Must be greater than 0.")
        loan_term = c2.number_input("Loan term", min_value=0, step=1, value=12,
                                    help="Must be greater than 0. Use the same unit as the training data.")

        st.subheader("Assets")
        st.caption("At least one asset value must be above 0.")
        c1, c2 = st.columns(2)
        residential = c1.number_input("Residential assets value", min_value=0, step=100000, value=8000000)
        commercial = c2.number_input("Commercial assets value", min_value=0, step=100000, value=3000000)
        luxury = c1.number_input("Luxury assets value", min_value=0, step=100000, value=10000000)
        bank = c2.number_input("Bank asset value", min_value=0, step=100000, value=4000000)

        submitted = st.form_submit_button("Predict approval", type="primary")

    errors = []
    if submitted:
        inputs = dict(
            no_of_dependents=dependents, education=education, self_employed=self_employed,
            income_annum=income, loan_amount=loan_amount, loan_term=loan_term, cibil_score=cibil,
            residential_assets_value=residential, commercial_assets_value=commercial,
            luxury_assets_value=luxury, bank_asset_value=bank,
        )
        try:
            prediction = predictor.predict_applicant(artifacts, **inputs)
            explanation = explainer.explain_prediction(shap_explainer, artifacts, prediction)
        except predictor.ValidationError as exc:
            errors = exc.errors
            st.session_state["last"] = None
        except explainer.ExplanationError as exc:
            errors = [str(exc)]
            st.session_state["last"] = None
        except Exception as exc:  # keep the app alive and show a readable message
            errors = [f"Something went wrong while assessing this applicant ({type(exc).__name__}: {exc})."]
            st.session_state["last"] = None
        else:
            st.session_state["history"] = history.add_assessment(
                st.session_state["history"], prediction.result, prediction.approval_probability
            )
            st.session_state["last"] = {
                "number": st.session_state["history"][-1]["number"],
                "prediction": prediction,
                "explanation": explanation,
                "warnings": predictor.range_warnings(prediction.inputs, load_ranges()),
            }

    for message in errors:
        st.error(message)

    last = st.session_state.get("last")
    if last:
        render_results(last)


def render_results(last):
    prediction = last["prediction"]
    explanation = last["explanation"]
    probability = prediction.approval_probability

    st.divider()
    st.subheader(f"Assessment #{last['number']}")
    tab_result, tab_xai = st.tabs(["Prediction result", "Why this result? (SHAP)"])

    with tab_result:
        left, right = st.columns([1, 1])
        with left:
            st.markdown(styles.result_banner_html(prediction.result, probability), unsafe_allow_html=True)
            st.markdown(styles.probability_bar_html(probability), unsafe_allow_html=True)
            for message in last["warnings"]:
                st.warning(message)
            st.caption(
                "This is the model's estimate from patterns in past data. It is not a guarantee "
                "of loan approval and should support, not replace, a lender's judgement."
            )
        with right:
            st.markdown("**Applicant information**")
            rows = [
                (
                    config.FRIENDLY_NAMES[name],
                    config.format_value(name, prediction.row.iloc[0][name]),
                    "Entered" if name in config.INPUT_FIELDS else "Calculated",
                )
                for name in config.FEATURE_COLUMNS
            ]
            st.table(pd.DataFrame(rows, columns=["Detail", "Value", "Source"]).set_index("Detail"))

    with tab_xai:
        st.markdown("**Top five factors behind this prediction**")
        st.table(explanation.top_factors)
        st.info(explanation.summary)

        st.markdown("**Waterfall chart**")
        figure = explainer.waterfall_figure(explanation)
        st.pyplot(figure)
        plt.close(figure)
        st.caption(
            f"The chart starts from the model's average approval probability "
            f"({explanation.base_value * 100:.1f}%) and adds each detail's push. It ends at "
            f"{explanation.probability * 100:.1f}%, the same approval probability shown in the result tab."
        )
        with st.expander("How to read this"):
            st.markdown(
                "- **Red bars** push the approval chance up; **blue bars** push it down.\n"
                "- Longer bars mean a bigger push.\n"
                "- The numbers beside each name are this applicant's values.\n"
                "- Assets appear both individually and as *Total assets*, so their combined "
                "effect may be shared between those rows.\n"
                "- These are the model's patterns, not proof of what causes approval."
            )


def page_history():
    st.title("Assessment history")
    st.caption(
        "Only the assessment number, prediction, probability and time are kept, and only "
        "for this browser session. Applicant details are not stored in the history."
    )
    entries = st.session_state["history"]
    if not entries:
        st.info("No assessments yet. Run one from the New Assessment page.")
        return
    st.dataframe(history.to_table(entries))
    st.button("Clear history", on_click=clear_history,
              help="Clears this table and the last result shown on the assessment page.")


def page_about():
    st.title("About CredExplain")
    st.markdown(
        """
**Introduction.** CredExplain is a decision-support prototype that predicts whether a loan
application is likely to be approved and explains the prediction in plain terms.

**Problem.** Many credit models give an answer with no reasons. A lender, and the applicant,
cannot see what drove it.

**Objective.** Pair a prediction with an explanation of the factors behind it.

**Machine learning approach.** The model was trained on a public loan-approval dataset
(4,269 applicants, 13 columns) with a Random Forest, which combines the votes of many decision
trees. Inputs are 11 details entered by the user plus 3 calculated features (total assets,
loan-to-income and loan-to-assets), 14 in all. A Logistic Regression model was the baseline.

**Explainable AI and SHAP.** SHAP splits one prediction into a contribution from each feature.
Starting from the model's average approval probability, the contributions add up exactly to the
probability shown for the applicant. CredExplain uses SHAP's TreeExplainer, which is built for
tree models.

**Technology.** Python, Streamlit, pandas, NumPy, scikit-learn, SHAP, Matplotlib and Joblib.
"""
    )
    st.subheader("Limitations")
    st.markdown(
        """
- **Educational prototype.** It is not validated for real lending and must not make decisions
  about real people.
- **It predicts approval, not repayment.** The data records past approval decisions, so the
  model learns those decisions, including any bias in them.
- **Very high test accuracy.** The notebook reports about 99.9% accuracy on its test split.
  Real credit models rarely score this high. In this dataset the credit score carried most of
  the Random Forest's importance (about 79%), which fits approvals that follow a simple
  credit-score pattern. Treat the figure as a property of this dataset, not real-world
  performance.
- **SHAP is not causation.** It shows how the model used the inputs. Correlated inputs, such as
  individual assets and total assets, can share credit between them.
- **One dataset.** Behaviour on applicants unlike the training data is unreliable. The app warns
  when an entry falls outside the training range, when `data.csv` is available.
"""
    )
    st.subheader("Future scope")
    st.markdown(
        """
- Train on repayment outcomes instead of approval decisions.
- Test on data from other lenders and check fairness across groups.
- Add counterfactual advice ("what would change the result").
- Add an optional audit log with proper consent and access controls.
"""
    )


# ---------- main ----------

def main():
    st.session_state.setdefault("page", "Dashboard")
    st.session_state.setdefault("history", history.clear())
    st.session_state.setdefault("last", None)

    styles.inject_css(st)
    st.sidebar.markdown(styles.brand_html(), unsafe_allow_html=True)
    st.sidebar.write("")
    st.sidebar.radio("Navigation", PAGES, key="page", label_visibility="collapsed")
    st.sidebar.caption("Educational prototype. Not a lending authority.")

    try:
        artifacts, shap_explainer = load_bundle()
    except predictor.ArtifactError as exc:
        st.error(f"The model could not be loaded. {exc}")
        st.stop()
    except ImportError as exc:
        st.error(f"A required library is missing ({exc}). Run: pip install -r requirements.txt")
        st.stop()
    except Exception as exc:
        st.error(f"Startup failed ({type(exc).__name__}: {exc}).")
        st.stop()

    page = st.session_state["page"]
    if page == "Dashboard":
        page_dashboard()
    elif page == "New Assessment":
        page_assessment(artifacts, shap_explainer)
    elif page == "Assessment History":
        page_history()
    else:
        page_about()


main()
