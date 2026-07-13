"""
Gold layer: join the cleaned silver tables into business-ready,
analytics-friendly tables:

  - company_360: one row per company combining registry + market + financial data
  - market_summary: rolling price/volatility statistics per company
  - filing_activity_summary: filing frequency/recency per company

These gold tables are the direct input to the AI scoring layer
(src/ai/*.py).
"""

import yaml
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window

from src.utils.logger import get_logger
from src.utils.spark_session import get_spark_session

logger = get_logger(__name__)


def build_market_summary(spark: SparkSession, silver_path: str) -> DataFrame:
    """Rolling volatility, return, and volume statistics per ticker over the
    trailing 14 weeks (~70 trading days), matching the project's 14-week
    analysis window."""
    price = spark.read.parquet(f"{silver_path}/price_history")

    w = Window.partitionBy("ticker").orderBy("trade_date").rowsBetween(-69, 0)

    summary = (
        price.withColumn("rolling_avg_close", F.avg("close_price").over(w))
        .withColumn("rolling_volatility", F.stddev("daily_return").over(w))
        .withColumn("rolling_avg_volume", F.avg("volume").over(w))
        .groupBy("ticker")
        .agg(
            F.max("trade_date").alias("as_of_date"),
            F.last("close_price").alias("latest_close_price"),
            F.last("rolling_avg_close").alias("rolling_14w_avg_close"),
            F.last("rolling_volatility").alias("rolling_14w_volatility"),
            F.last("rolling_avg_volume").alias("rolling_14w_avg_volume"),
            F.avg("daily_return").alias("avg_daily_return"),
        )
    )
    return summary


def build_filing_activity_summary(spark: SparkSession, silver_path: str) -> DataFrame:
    """Filing frequency and recency signals, used as risk features
    (e.g. an overdue confirmation statement or a long filing gap is a
    red flag)."""
    filings = spark.read.parquet(f"{silver_path}/filing_events")

    summary = filings.groupBy("company_number").agg(
        F.count("*").alias("total_filings"),
        F.max("filing_date").alias("most_recent_filing_date"),
        F.countDistinct("filing_category").alias("distinct_filing_categories"),
    )
    summary = summary.withColumn(
        "days_since_last_filing",
        F.datediff(F.current_date(), F.col("most_recent_filing_date")),
    )
    return summary


def build_company_360(
    spark: SparkSession,
    silver_path: str,
    companies_config_path: str,
    market_summary: DataFrame,
    filing_summary: DataFrame,
) -> DataFrame:
    """The master company-level table joining registry, market, and filing data."""
    profile = spark.read.parquet(f"{silver_path}/company_profile")
    fundamentals = spark.read.parquet(f"{silver_path}/fundamentals")

    with open(companies_config_path, "r") as f:
        companies = yaml.safe_load(f)["companies"]
    mapping_df = spark.createDataFrame(
        [(c["company_number"], c["ticker"], c["name"]) for c in companies],
        ["company_number", "ticker", "company_name_ref"],
    )

    company_360 = (
        mapping_df.join(profile, on="company_number", how="left")
        .join(filing_summary, on="company_number", how="left")
        .join(fundamentals, mapping_df.ticker == fundamentals["_ticker"], how="left")
        .join(market_summary, on="ticker", how="left")
    )

    # Prefer the registry name, fall back to the config reference name.
    company_360 = company_360.withColumn(
        "company_name",
        F.coalesce(F.col("company_name"), F.col("company_name_ref")),
    ).drop("company_name_ref", "_ticker")

    return company_360


def run_gold_layer(config_path: str = "./config/config.yaml") -> None:
    spark = get_spark_session(config_path)
    with open(config_path, "r") as f:
        full_cfg = yaml.safe_load(f)
    cfg = full_cfg["data_lake"]
    companies_config_path = full_cfg["run"]["companies_config"]

    silver_path = cfg["silver_path"]
    gold_path = cfg["gold_path"]

    market_summary = build_market_summary(spark, silver_path)
    filing_summary = build_filing_activity_summary(spark, silver_path)
    company_360 = build_company_360(
        spark, silver_path, companies_config_path, market_summary, filing_summary
    )

    tables = {
        "market_summary": market_summary,
        "filing_activity_summary": filing_summary,
        "company_360": company_360,
    }

    for table_name, df in tables.items():
        out_path = f"{gold_path}/{table_name}"
        df.write.mode("overwrite").parquet(out_path)
        logger.info(f"Wrote gold table '{table_name}' ({df.count()} rows) -> {out_path}")

    logger.info("Gold layer processing complete.")


if __name__ == "__main__":
    run_gold_layer()
