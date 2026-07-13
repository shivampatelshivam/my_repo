"""
Silver layer: parse the raw JSON blobs stored in bronze, apply cleaning
rules (type casting, deduplication, null handling), and produce clean,
conformed tables ready for analytics: company_profile, filing_events,
price_history, fundamentals.
"""

import yaml
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import (
    ArrayType,
    MapType,
    StringType,
)

from src.utils.logger import get_logger
from src.utils.spark_session import get_spark_session

logger = get_logger(__name__)


def build_company_profile_silver(spark: SparkSession, bronze_tables: str) -> DataFrame:
    """Parse the profile JSON into a flat, typed company_profile table."""
    raw = spark.read.parquet(f"{bronze_tables}/companies_house_profile")

    # Extract only the fields we need from the raw JSON string using get_json_object,
    # which is more robust than a rigid schema when Companies House adds fields.
    parsed = raw.select(
        "company_number",
        "ingest_date",
        F.get_json_object("raw_json", "$.company_name").alias("company_name"),
        F.get_json_object("raw_json", "$.company_status").alias("company_status"),
        F.get_json_object("raw_json", "$.type").alias("company_type"),
        F.get_json_object("raw_json", "$.date_of_creation").alias("date_of_creation"),
        F.get_json_object("raw_json", "$.sic_codes").alias("sic_codes_raw"),
        F.get_json_object("raw_json", "$.jurisdiction").alias("jurisdiction"),
        F.get_json_object("raw_json", "$.accounts.next_due").alias("accounts_next_due"),
        F.get_json_object("raw_json", "$.accounts.last_accounts.made_up_to").alias(
            "last_accounts_made_up_to"
        ),
        F.get_json_object("raw_json", "$.confirmation_statement.overdue").alias(
            "confirmation_statement_overdue"
        ),
        F.get_json_object("raw_json", "$._source_company_name").alias("source_company_name"),
    )

    cleaned = (
        parsed.withColumn("date_of_creation", F.to_date("date_of_creation"))
        .withColumn("accounts_next_due", F.to_date("accounts_next_due"))
        .withColumn("last_accounts_made_up_to", F.to_date("last_accounts_made_up_to"))
        .withColumn(
            "confirmation_statement_overdue",
            F.col("confirmation_statement_overdue").cast("boolean"),
        )
        .dropDuplicates(["company_number"])
    )
    return cleaned


def build_filing_events_silver(spark: SparkSession, bronze_tables: str) -> DataFrame:
    """Explode the filing history JSON array into one row per filing event."""
    raw = spark.read.parquet(f"{bronze_tables}/companies_house_filing_history")

    items_array = F.from_json(
        F.get_json_object("raw_json", "$.items"),
        ArrayType(MapType(StringType(), StringType())),
    )

    exploded = raw.withColumn("item", F.explode(items_array)).select(
        "company_number",
        "ingest_date",
        F.col("item")["category"].alias("filing_category"),
        F.col("item")["type"].alias("filing_type"),
        F.col("item")["date"].alias("filing_date"),
        F.col("item")["description"].alias("filing_description"),
    )

    cleaned = exploded.withColumn("filing_date", F.to_date("filing_date")).dropDuplicates(
        ["company_number", "filing_type", "filing_date"]
    )
    return cleaned


def build_price_history_silver(spark: SparkSession, bronze_tables: str) -> DataFrame:
    """Clean and standardise the daily OHLCV price history."""
    raw = spark.read.parquet(f"{bronze_tables}/yahoo_finance_price_history")

    cleaned = (
        raw.withColumnRenamed("Date", "trade_date")
        .withColumnRenamed("Open", "open_price")
        .withColumnRenamed("High", "high_price")
        .withColumnRenamed("Low", "low_price")
        .withColumnRenamed("Close", "close_price")
        .withColumnRenamed("Volume", "volume")
        .withColumn("trade_date", F.to_date("trade_date"))
        .filter(F.col("close_price").isNotNull())
        .dropDuplicates(["ticker", "trade_date"])
    )

    # Daily return, used downstream for volatility / risk features.
    from pyspark.sql.window import Window

    w = Window.partitionBy("ticker").orderBy("trade_date")
    cleaned = cleaned.withColumn(
        "daily_return",
        (F.col("close_price") - F.lag("close_price").over(w)) / F.lag("close_price").over(w),
    )
    return cleaned


def build_fundamentals_silver(spark: SparkSession, bronze_tables: str) -> DataFrame:
    """Type-cast the fundamentals table and handle missing financial ratios."""
    raw = spark.read.parquet(f"{bronze_tables}/yahoo_finance_fundamentals")

    numeric_cols = [
        "marketCap",
        "trailingPE",
        "forwardPE",
        "priceToBook",
        "debtToEquity",
        "returnOnEquity",
        "returnOnAssets",
        "revenueGrowth",
        "grossMargins",
        "operatingMargins",
        "profitMargins",
        "currentRatio",
        "quickRatio",
        "totalDebt",
        "totalCash",
        "freeCashflow",
        "beta",
        "dividendYield",
    ]

    df = raw
    for col_name in numeric_cols:
        if col_name in df.columns:
            df = df.withColumn(col_name, F.col(col_name).cast("double"))

    df = df.dropDuplicates(["_ticker"])
    return df


def run_silver_layer(config_path: str = "./config/config.yaml") -> None:
    spark = get_spark_session(config_path)
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)["data_lake"]

    bronze_tables = f"{cfg['bronze_path']}/tables"
    silver_path = cfg["silver_path"]

    tables = {
        "company_profile": build_company_profile_silver(spark, bronze_tables),
        "filing_events": build_filing_events_silver(spark, bronze_tables),
        "price_history": build_price_history_silver(spark, bronze_tables),
        "fundamentals": build_fundamentals_silver(spark, bronze_tables),
    }

    for table_name, df in tables.items():
        out_path = f"{silver_path}/{table_name}"
        df.write.mode("overwrite").parquet(out_path)
        logger.info(f"Wrote silver table '{table_name}' ({df.count()} rows) -> {out_path}")

    logger.info("Silver layer processing complete.")


if __name__ == "__main__":
    run_silver_layer()
