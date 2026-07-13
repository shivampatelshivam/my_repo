"""
End-to-end pipeline orchestrator.

Runs, in order:
  1. Ingestion  -> Companies House + Yahoo Finance raw data landed in bronze/raw
  2. Bronze     -> raw files loaded into standardised bronze Parquet tables
  3. Silver     -> cleaned, typed, conformed tables
  4. Gold       -> business-level aggregates (company_360, market_summary, ...)
  5. AI layer   -> performance scoring, risk scoring, anomaly detection, XAI

Usage:
    python -m src.pipeline_runner                # run everything
    python -m src.pipeline_runner --stage ingest  # run a single stage
    python -m src.pipeline_runner --stage bronze
    python -m src.pipeline_runner --stage silver
    python -m src.pipeline_runner --stage gold
    python -m src.pipeline_runner --stage ai
"""

import argparse
from pathlib import Path

from src.utils.logger import get_logger

logger = get_logger("pipeline_runner")


def run_ingest():
    from src.ingestion.companies_house_api import ingest_companies_house
    from src.ingestion.yahoo_finance_api import ingest_yahoo_finance

    logger.info("=== STAGE 1/5: INGESTION ===")
    ingest_companies_house()
    ingest_yahoo_finance()


def run_bronze():
    from src.bronze.bronze_ingest import run_bronze_layer

    logger.info("=== STAGE 2/5: BRONZE ===")
    run_bronze_layer()


def run_silver():
    from src.silver.silver_transform import run_silver_layer

    logger.info("=== STAGE 3/5: SILVER ===")
    run_silver_layer()


def run_gold():
    from src.gold.gold_aggregate import run_gold_layer

    logger.info("=== STAGE 4/5: GOLD ===")
    run_gold_layer()


def run_ai():
    from src.ai.anomaly_detection import detect_anomalies
    from src.ai.explainability import explain_heuristic_risk_scores
    from src.ai.performance_scoring import compute_performance_scores
    from src.ai.risk_scoring import compute_heuristic_risk_scores
    from src.utils.spark_session import get_spark_session

    logger.info("=== STAGE 5/5: AI SCORING (performance, risk, anomaly, XAI) ===")
    spark = get_spark_session()
    company_360 = spark.read.parquet("./data/gold/company_360").toPandas()

    performance_scores = compute_performance_scores(company_360)
    risk_scores = compute_heuristic_risk_scores(company_360)
    anomalies = detect_anomalies(company_360)
    shap_df = explain_heuristic_risk_scores(company_360, risk_scores)

    out_dir = Path("./data/gold/ai_outputs")
    out_dir.mkdir(parents=True, exist_ok=True)
    performance_scores.to_csv(out_dir / "performance_scores.csv", index=False)
    risk_scores.to_csv(out_dir / "risk_scores.csv", index=False)
    anomalies.to_csv(out_dir / "anomaly_flags.csv", index=False)

    logger.info(f"AI outputs written to {out_dir}/")
    logger.info("\nPerformance scores:\n" + performance_scores.to_string(index=False))
    logger.info("\nRisk scores:\n" + risk_scores.to_string(index=False))
    logger.info("\nAnomaly flags:\n" + anomalies.to_string(index=False))


STAGES = {
    "ingest": run_ingest,
    "bronze": run_bronze,
    "silver": run_silver,
    "gold": run_gold,
    "ai": run_ai,
}


def main():
    parser = argparse.ArgumentParser(description="Corporate Data Lakehouse Pipeline runner")
    parser.add_argument(
        "--stage",
        choices=list(STAGES.keys()) + ["all"],
        default="all",
        help="Which pipeline stage to run (default: all)",
    )
    args = parser.parse_args()

    if args.stage == "all":
        for stage_fn in STAGES.values():
            stage_fn()
    else:
        STAGES[args.stage]()

    logger.info("Pipeline run complete.")


if __name__ == "__main__":
    main()
