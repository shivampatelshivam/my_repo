"""
Company performance scoring.

Combines profitability, growth, and market-momentum features from the
gold `company_360` table into a single 0-100 performance score per
company using a weighted composite (transparent by construction, so it
also acts as a sanity check against the SHAP-based risk model in
explainability.py).
"""

import pandas as pd

from src.utils.logger import get_logger

logger = get_logger(__name__)

# Feature -> (weight, higher_is_better)
PERFORMANCE_FEATURES = {
    "revenueGrowth": (0.25, True),
    "returnOnEquity": (0.20, True),
    "returnOnAssets": (0.15, True),
    "operatingMargins": (0.15, True),
    "profitMargins": (0.15, True),
    "avg_daily_return": (0.10, True),
}


def _min_max_normalise(series: pd.Series) -> pd.Series:
    if series.max() == series.min():
        return series.apply(lambda _: 0.5)
    return (series - series.min()) / (series.max() - series.min())


def compute_performance_scores(company_360_pdf: pd.DataFrame) -> pd.DataFrame:
    """
    Returns a DataFrame with company_number, company_name, and
    performance_score (0-100, higher = better performing).
    """
    df = company_360_pdf.copy()

    available_features = [f for f in PERFORMANCE_FEATURES if f in df.columns]
    missing = set(PERFORMANCE_FEATURES) - set(available_features)
    if missing:
        logger.warning(f"Performance scoring missing features (will be skipped): {missing}")

    total_weight = sum(PERFORMANCE_FEATURES[f][0] for f in available_features)

    score = pd.Series(0.0, index=df.index)
    for feature in available_features:
        weight, higher_is_better = PERFORMANCE_FEATURES[feature]
        normalised = _min_max_normalise(df[feature].fillna(df[feature].median()))
        if not higher_is_better:
            normalised = 1 - normalised
        score += (weight / total_weight) * normalised

    df["performance_score"] = (score * 100).round(2)
    df["performance_tier"] = pd.cut(
        df["performance_score"],
        bins=[-1, 33, 66, 100],
        labels=["Underperforming", "Average", "Strong"],
    )

    return df[["company_number", "company_name", "performance_score", "performance_tier"]].sort_values(
        "performance_score", ascending=False
    )


if __name__ == "__main__":
    # Example / manual test using the gold company_360 parquet table.
    from src.utils.spark_session import get_spark_session

    spark = get_spark_session()
    company_360 = spark.read.parquet("./data/gold/company_360").toPandas()
    scores = compute_performance_scores(company_360)
    print(scores.to_string(index=False))
