"""
Unit tests for the AI layer (performance scoring, risk scoring, anomaly
detection). These use small synthetic pandas DataFrames so they run fast
and don't require Spark or live API calls.
"""

import pandas as pd
import pytest

from src.ai.anomaly_detection import detect_anomalies
from src.ai.performance_scoring import compute_performance_scores
from src.ai.risk_scoring import compute_heuristic_risk_scores


@pytest.fixture
def sample_company_360():
    return pd.DataFrame(
        {
            "company_number": ["C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8"],
            "company_name": [f"Company {i}" for i in range(1, 9)],
            "revenueGrowth": [0.05, 0.10, -0.02, 0.15, 0.03, 0.20, -0.10, 0.08],
            "returnOnEquity": [0.12, 0.20, 0.05, 0.25, 0.10, 0.30, -0.05, 0.15],
            "returnOnAssets": [0.06, 0.10, 0.02, 0.12, 0.05, 0.15, -0.02, 0.08],
            "operatingMargins": [0.15, 0.20, 0.05, 0.25, 0.10, 0.30, 0.02, 0.18],
            "profitMargins": [0.10, 0.15, 0.03, 0.20, 0.08, 0.25, 0.01, 0.12],
            "avg_daily_return": [0.001, 0.002, -0.001, 0.003, 0.0005, 0.004, -0.002, 0.0015],
            "debtToEquity": [50, 120, 200, 80, 150, 30, 300, 90],
            "currentRatio": [1.5, 1.2, 0.8, 1.8, 1.0, 2.0, 0.5, 1.3],
            "quickRatio": [1.2, 1.0, 0.6, 1.5, 0.8, 1.7, 0.4, 1.1],
            "rolling_14w_volatility": [0.02, 0.03, 0.05, 0.015, 0.04, 0.01, 0.08, 0.025],
            "beta": [1.0, 1.2, 1.5, 0.8, 1.1, 0.6, 1.9, 1.0],
            "days_since_last_filing": [30, 60, 400, 20, 90, 10, 500, 45],
            "confirmation_statement_overdue": [False, False, True, False, False, False, True, False],
        }
    )


def test_performance_scores_within_bounds(sample_company_360):
    scores = compute_performance_scores(sample_company_360)
    assert set(scores.columns) == {"company_number", "company_name", "performance_score", "performance_tier"}
    assert scores["performance_score"].between(0, 100).all()
    assert len(scores) == len(sample_company_360)


def test_performance_scores_ranks_high_growth_company_top(sample_company_360):
    scores = compute_performance_scores(sample_company_360)
    top_company = scores.iloc[0]["company_number"]
    # Company 6 has the strongest growth/margins/returns in the fixture.
    assert top_company == "C6"


def test_risk_scores_within_bounds(sample_company_360):
    scores = compute_heuristic_risk_scores(sample_company_360)
    assert scores["risk_score"].between(0, 100).all()
    assert len(scores) == len(sample_company_360)


def test_risk_scores_flags_overdue_company_as_high_risk(sample_company_360):
    scores = compute_heuristic_risk_scores(sample_company_360).set_index("company_number")
    # C7 has the highest debt, lowest liquidity, highest volatility, and an
    # overdue confirmation statement -- it should be the highest risk score.
    assert scores["risk_score"].idxmax() == "C7"


def test_anomaly_detection_returns_expected_columns(sample_company_360):
    anomalies = detect_anomalies(sample_company_360, contamination=0.25)
    assert set(anomalies.columns) == {
        "company_number",
        "company_name",
        "anomaly_score",
        "is_anomaly",
    }
    assert anomalies["anomaly_score"].between(0, 100).all()
    assert anomalies["is_anomaly"].dtype == bool


def test_anomaly_detection_flags_at_least_one_company(sample_company_360):
    anomalies = detect_anomalies(sample_company_360, contamination=0.25)
    assert anomalies["is_anomaly"].sum() >= 1
