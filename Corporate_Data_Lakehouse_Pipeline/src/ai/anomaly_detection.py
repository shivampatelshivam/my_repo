"""
Anomaly detection across the 8 companies using Isolation Forest.

Flags companies whose combined financial + market profile looks unusual
relative to the peer group -- e.g. an unexpected spike in volatility, an
outlier debt ratio, or a sudden drop in margins. This is a peer-relative
signal (it needs at least a handful of companies to compare against),
which fits the project's 8-company universe.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from src.utils.logger import get_logger

logger = get_logger(__name__)

ANOMALY_FEATURES = [
    "debtToEquity",
    "currentRatio",
    "returnOnEquity",
    "revenueGrowth",
    "rolling_14w_volatility",
    "avg_daily_return",
    "beta",
]


def detect_anomalies(
    company_360_pdf: pd.DataFrame, contamination: float = 0.08, random_state: int = 42
) -> pd.DataFrame:
    """
    Returns the input DataFrame's key columns plus:
      - anomaly_score: higher = more anomalous (rescaled so 0 = typical)
      - is_anomaly: boolean flag from Isolation Forest

    Note: with only 8 companies, `contamination` effectively controls how
    many companies get flagged; keep it low (e.g. 0.08-0.15) so only the
    clearest outliers are marked.
    """
    df = company_360_pdf.copy()
    available_features = [f for f in ANOMALY_FEATURES if f in df.columns]
    missing = set(ANOMALY_FEATURES) - set(available_features)
    if missing:
        logger.warning(f"Anomaly detection missing features (will be skipped): {missing}")

    X = df[available_features].fillna(df[available_features].median())
    X_scaled = StandardScaler().fit_transform(X)

    model = IsolationForest(contamination=contamination, random_state=random_state, n_estimators=200)
    model.fit(X_scaled)

    # decision_function: higher = more normal. Flip sign so higher = more anomalous,
    # then min-max rescale to a friendly 0-100 range.
    raw_scores = -model.decision_function(X_scaled)
    df["anomaly_score"] = (
        100 * (raw_scores - raw_scores.min()) / (raw_scores.max() - raw_scores.min() + 1e-9)
    ).round(2)
    df["is_anomaly"] = model.predict(X_scaled) == -1

    return df[
        ["company_number", "company_name", "anomaly_score", "is_anomaly"]
    ].sort_values("anomaly_score", ascending=False)


if __name__ == "__main__":
    from src.utils.spark_session import get_spark_session

    spark = get_spark_session()
    company_360 = spark.read.parquet("./data/gold/company_360").toPandas()
    anomalies = detect_anomalies(company_360)
    print(anomalies.to_string(index=False))
