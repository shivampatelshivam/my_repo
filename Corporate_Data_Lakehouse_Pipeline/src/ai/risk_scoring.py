"""
Company risk scoring using a Gradient Boosting model.

Because a labelled "ground truth" risk outcome (e.g. insolvency) is not
realistically available for 8 large listed companies within a student
project, this module supports two modes:

1. `train_supervised_model()` - if you provide/construct a labelled
   training set (risk_label: 0=low risk, 1=high risk), this trains a
   real classifier.
2. `compute_heuristic_risk_scores()` - a transparent, rule-based
   fallback that always works out-of-the-box, combining leverage,
   volatility, liquidity, and filing-compliance signals into a 0-100
   risk score. This is what powers the default pipeline run, and its
   output doubles as the training label if you later want to bootstrap
   the supervised model.

Both paths feed the same downstream anomaly detection and explainability
(SHAP) modules.
"""

from typing import Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split

from src.utils.logger import get_logger

logger = get_logger(__name__)

RISK_FEATURES = [
    "debtToEquity",
    "currentRatio",
    "quickRatio",
    "rolling_14w_volatility",
    "beta",
    "days_since_last_filing",
    "confirmation_statement_overdue",
]


def compute_heuristic_risk_scores(company_360_pdf: pd.DataFrame) -> pd.DataFrame:
    """
    Transparent rule-based risk score (0-100, higher = riskier), built from:
      - leverage (debtToEquity)              -> higher = riskier
      - liquidity (currentRatio, quickRatio)  -> lower = riskier
      - volatility (rolling_14w_volatility)   -> higher = riskier
      - beta                                  -> higher = riskier
      - filing compliance                     -> overdue / stale = riskier
    """
    df = company_360_pdf.copy()

    def norm(series, invert=False):
        series = series.fillna(series.median())
        if series.max() == series.min():
            out = pd.Series(0.5, index=series.index)
        else:
            out = (series - series.min()) / (series.max() - series.min())
        return 1 - out if invert else out

    risk = pd.Series(0.0, index=df.index)
    weights_used = 0.0

    if "debtToEquity" in df.columns:
        risk += 0.25 * norm(df["debtToEquity"])
        weights_used += 0.25
    if "currentRatio" in df.columns:
        risk += 0.15 * norm(df["currentRatio"], invert=True)
        weights_used += 0.15
    if "quickRatio" in df.columns:
        risk += 0.15 * norm(df["quickRatio"], invert=True)
        weights_used += 0.15
    if "rolling_14w_volatility" in df.columns:
        risk += 0.20 * norm(df["rolling_14w_volatility"])
        weights_used += 0.20
    if "beta" in df.columns:
        risk += 0.10 * norm(df["beta"])
        weights_used += 0.10
    if "days_since_last_filing" in df.columns:
        risk += 0.15 * norm(df["days_since_last_filing"])
        weights_used += 0.15

    if weights_used > 0:
        risk = risk / weights_used

    # Confirmation statement overdue is a hard compliance flag: bump risk directly.
    if "confirmation_statement_overdue" in df.columns:
        risk = risk + df["confirmation_statement_overdue"].fillna(False).astype(int) * 0.10
        risk = risk.clip(upper=1.0)

    df["risk_score"] = (risk * 100).round(2)
    df["risk_tier"] = pd.cut(
        df["risk_score"], bins=[-1, 33, 66, 101], labels=["Low", "Medium", "High"]
    )

    return df[["company_number", "company_name", "risk_score", "risk_tier"]].sort_values(
        "risk_score", ascending=False
    )


def train_supervised_model(
    training_pdf: pd.DataFrame, label_col: str = "risk_label", test_size: float = 0.2, random_state: int = 42
) -> Tuple[GradientBoostingClassifier, pd.DataFrame]:
    """
    Train a GradientBoostingClassifier on labelled data.

    training_pdf must contain the columns in RISK_FEATURES plus label_col.
    Returns (fitted_model, X_test) so callers can immediately pass X_test
    into the SHAP explainer in explainability.py.
    """
    available_features = [f for f in RISK_FEATURES if f in training_pdf.columns]
    X = training_pdf[available_features].fillna(training_pdf[available_features].median())
    y = training_pdf[label_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y if y.nunique() > 1 else None
    )

    model = GradientBoostingClassifier(random_state=random_state)
    model.fit(X_train, y_train)

    train_acc = model.score(X_train, y_train)
    test_acc = model.score(X_test, y_test) if len(X_test) else float("nan")
    logger.info(f"Risk model trained. Train accuracy={train_acc:.3f}, Test accuracy={test_acc:.3f}")

    return model, X_test


if __name__ == "__main__":
    from src.utils.spark_session import get_spark_session

    spark = get_spark_session()
    company_360 = spark.read.parquet("./data/gold/company_360").toPandas()
    scores = compute_heuristic_risk_scores(company_360)
    print(scores.to_string(index=False))
