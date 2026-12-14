"""SHAP explanations for one applicant, using the saved Random Forest.

This is the notebook's explain_applicant(), split into data (this module) and
display (app.py). SHAP shows how the model used each detail. It does not show
what causes a loan outcome in real life.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass

import matplotlib

matplotlib.use("Agg")  # draw to memory; Streamlit shows the figure
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import config  # noqa: E402

_PLOT_LOCK = threading.Lock()


class ExplanationError(RuntimeError):
    """The SHAP numbers could not be produced or do not match the model."""


@dataclass(frozen=True)
class ExplanationResult:
    contributions: np.ndarray   # 14 pushes toward Approved, in feature order
    base_value: float           # model's average Approved probability (the starting point)
    probability: float          # the model's Approved probability for this applicant
    top_indices: list           # positions of the 5 biggest pushes, biggest first
    top_factors: pd.DataFrame   # the table shown to the user
    summary: str                # plain-language summary
    feature_values: np.ndarray  # the applicant's 14 values, in feature order


def build_explainer(model):
    """Create the SHAP TreeExplainer once (the app caches it)."""
    import shap  # imported here so the rest of the app works without it for tests

    return shap.TreeExplainer(model)


def _join(names):
    names = list(names)
    if len(names) <= 1:
        return "".join(names)
    return ", ".join(names[:-1]) + " and " + names[-1]


def explain_prediction(shap_explainer, artifacts, prediction) -> ExplanationResult:
    """Explain the Approved probability for one applicant and verify it adds up."""
    row = prediction.row
    sv = shap_explainer(row)
    values = np.asarray(sv.values)
    base = np.asarray(sv.base_values).reshape(-1)
    if values.ndim != 3:
        raise ExplanationError(
            f"Unexpected SHAP output shape {values.shape}; expected (1, 14, 2). "
            "Check that the installed shap version matches requirements.txt."
        )

    index = list(artifacts.model.classes_).index(config.APPROVED_CLASS)
    contributions = values[0, :, index].astype(float)
    base_value = float(base[index])
    probability = prediction.approval_probability

    # SHAP's rule: starting point + all pushes = the model's probability.
    if not np.isclose(base_value + contributions.sum(), probability, rtol=1e-6, atol=1e-6):
        raise ExplanationError(
            "The SHAP values do not add up to the model's probability, so the explanation "
            "was not shown."
        )

    names = list(row.columns)
    top = [int(i) for i in np.argsort(-np.abs(contributions), kind="stable")[:5]]
    table = pd.DataFrame(
        {
            "Feature": [config.FRIENDLY_NAMES[names[i]] for i in top],
            "Applicant's value": [config.format_value(names[i], row.iloc[0, i]) for i in top],
            "Effect on approval chance": [f"{contributions[i] * 100:+.1f} points" for i in top],
            "Supports": ["Approval" if contributions[i] > 0 else "Rejection" for i in top],
        }
    )
    table.index = range(1, len(table) + 1)
    table.index.name = "Rank"

    raised = [config.FRIENDLY_NAMES[names[i]] for i in top if contributions[i] > 0]
    lowered = [config.FRIENDLY_NAMES[names[i]] for i in top if contributions[i] < 0]
    biggest = top[0]
    direction = "raised" if contributions[biggest] > 0 else "lowered"

    lines = [
        f"The model puts this applicant's chance of approval at {probability * 100:.1f}%, "
        f"so it predicts **{prediction.result}**.",
        f"The biggest single factor was **{config.FRIENDLY_NAMES[names[biggest]]}**, which "
        f"{direction} the approval chance by {abs(contributions[biggest]) * 100:.1f} points.",
    ]
    if raised:
        lines.append(f"Among the top five factors, these raised the approval chance: {_join(raised)}.")
    if lowered:
        lines.append(f"These lowered it: {_join(lowered)}.")
    lines.append(
        "These numbers describe how the model used each detail. They do not show what "
        "causes a loan to be approved or rejected in real life."
    )

    return ExplanationResult(
        contributions=contributions,
        base_value=base_value,
        probability=probability,
        top_indices=top,
        top_factors=table,
        summary=" ".join(lines),
        feature_values=row.iloc[0].to_numpy(dtype=float),
    )


def waterfall_figure(explanation: ExplanationResult):
    """Draw the SHAP waterfall for the Approved probability. The caller closes the figure."""
    import shap

    exp = shap.Explanation(
        values=explanation.contributions,
        base_values=explanation.base_value,
        data=explanation.feature_values,
        feature_names=[config.FRIENDLY_NAMES[n] for n in config.FEATURE_COLUMNS],
    )
    with _PLOT_LOCK:  # matplotlib's "current figure" is shared, so draw one at a time
        plt.close("all")
        plt.figure()
        shap.plots.waterfall(exp, max_display=10, show=False)
        return plt.gcf()
