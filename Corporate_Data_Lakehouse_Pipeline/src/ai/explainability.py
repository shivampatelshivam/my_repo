"""
Explainable AI (XAI) layer.

Uses SHAP (SHapley Additive exPlanations) to explain *why* the risk
model produced the score it did for each company, so the risk output
is not a black box. Two entry points are provided:

  - explain_heuristic_risk_scores(): explains the transparent weighted
    risk score from risk_scoring.compute_heuristic_risk_scores by
    training a lightweight surrogate GradientBoostingRegressor on the
    same features + score, then explaining that surrogate with SHAP.
    This lets you show SHAP-style plots even without a labelled
    classifier.
  - explain_trained_model(): explains a real GradientBoostingClassifier
    produced by risk_scoring.train_supervised_model, via TreeExplainer.

Both return a tidy per-company, per-feature SHAP value table plus a
matplotlib summary plot saved to disk.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless-safe backend for saving figures without a display
import matplotlib.pyplot as plt
import pandas as pd
import shap
from sklearn.ensemble import GradientBoostingRegressor

from src.ai.risk_scoring import RISK_FEATURES
from src.utils.logger import get_logger

logger = get_logger(__name__)


def _prep_features(company_360_pdf: pd.DataFrame) -> pd.DataFrame:
    available = [f for f in RISK_FEATURES if f in company_360_pdf.columns]
    X = company_360_pdf[available].fillna(company_360_pdf[available].median())
    return X


def explain_heuristic_risk_scores(
    company_360_pdf: pd.DataFrame,
    risk_scores_pdf: pd.DataFrame,
    output_dir: str = "./data/gold/xai",
) -> pd.DataFrame:
    """
    Fit a surrogate regressor that reproduces the heuristic risk score
    from the raw features, then explain it with SHAP TreeExplainer.
    The surrogate exists purely so we have a tree model to explain --
    the *scores* being explained are the same heuristic scores used
    everywhere else in the pipeline.
    """
    merged = company_360_pdf.merge(
        risk_scores_pdf[["company_number", "risk_score"]], on="company_number", how="inner"
    )

    X = _prep_features(merged)
    y = merged["risk_score"]

    surrogate = GradientBoostingRegressor(random_state=42)
    surrogate.fit(X, y)

    explainer = shap.TreeExplainer(surrogate)
    shap_values = explainer.shap_values(X)

    shap_df = pd.DataFrame(shap_values, columns=X.columns)
    shap_df.insert(0, "company_number", merged["company_number"].values)
    shap_df.insert(1, "company_name", merged["company_name"].values)

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    shap_df.to_csv(f"{output_dir}/risk_shap_values.csv", index=False)

    # Global feature-importance summary plot (bar chart of mean |SHAP value|).
    fig = plt.figure()
    shap.summary_plot(shap_values, X, plot_type="bar", show=False)
    fig.tight_layout()
    fig.savefig(f"{output_dir}/risk_shap_summary.png", dpi=150)
    plt.close(fig)

    logger.info(f"Saved SHAP explanations to {output_dir}/risk_shap_values.csv and risk_shap_summary.png")
    return shap_df


def explain_trained_model(model, X_test: pd.DataFrame, output_dir: str = "./data/gold/xai") -> pd.DataFrame:
    """Explain a real trained GradientBoostingClassifier with SHAP TreeExplainer."""
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)

    shap_df = pd.DataFrame(shap_values, columns=X_test.columns, index=X_test.index)

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    shap_df.to_csv(f"{output_dir}/trained_model_shap_values.csv")

    fig = plt.figure()
    shap.summary_plot(shap_values, X_test, plot_type="bar", show=False)
    fig.tight_layout()
    fig.savefig(f"{output_dir}/trained_model_shap_summary.png", dpi=150)
    plt.close(fig)

    logger.info(f"Saved SHAP explanations to {output_dir}/trained_model_shap_values.csv")
    return shap_df


def top_risk_drivers(shap_df: pd.DataFrame, company_number: str, top_n: int = 3) -> pd.Series:
    """Return the top_n features (by absolute SHAP value) driving a single
    company's risk score -- useful for a one-line 'why' explanation."""
    feature_cols = [c for c in shap_df.columns if c not in ("company_number", "company_name")]
    row = shap_df.set_index("company_number").loc[company_number, feature_cols]
    return row.abs().sort_values(ascending=False).head(top_n)


if __name__ == "__main__":
    from src.ai.risk_scoring import compute_heuristic_risk_scores
    from src.utils.spark_session import get_spark_session

    spark = get_spark_session()
    company_360 = spark.read.parquet("./data/gold/company_360").toPandas()
    risk_scores = compute_heuristic_risk_scores(company_360)
    shap_df = explain_heuristic_risk_scores(company_360, risk_scores)
    print(shap_df.to_string(index=False))
