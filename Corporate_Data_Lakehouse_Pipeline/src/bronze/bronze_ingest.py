"""
Bronze layer: read the raw files dropped by the ingestion clients
(src/ingestion/*) and register them as Spark tables/Parquet with minimal
change -- just standardising schema-on-read. No business logic here.
"""

import glob
import json
from pathlib import Path

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from src.utils.logger import get_logger
from src.utils.spark_session import get_spark_session

logger = get_logger(__name__)


def load_companies_house_bronze(spark: SparkSession, raw_root: str, bronze_out: str) -> None:
    """Flatten the per-company JSON files Companies House ingestion produced
    into four bronze Parquet tables: profile, officers, filing_history, psc."""

    record_types = ["profile", "officers", "filing_history", "psc"]

    for record_type in record_types:
        files = glob.glob(f"{raw_root}/ingest_date=*/*/{record_type}.json")
        if not files:
            logger.warning(f"No raw files found for record type '{record_type}'")
            continue

        rows = []
        for file_path in files:
            with open(file_path, "r") as f:
                payload = json.load(f)
            company_number = Path(file_path).parent.name
            ingest_date = Path(file_path).parent.parent.name.split("=")[1]
            rows.append(
                {
                    "company_number": company_number,
                    "ingest_date": ingest_date,
                    "raw_json": json.dumps(payload),
                }
            )

        df = spark.createDataFrame(rows)
        out_path = f"{bronze_out}/companies_house_{record_type}"
        df.write.mode("overwrite").partitionBy("ingest_date").parquet(out_path)
        logger.info(f"Wrote bronze table companies_house_{record_type} ({df.count()} rows) -> {out_path}")


def load_yahoo_finance_bronze(spark: SparkSession, raw_root: str, bronze_out: str) -> None:
    """Load raw price history CSVs and fundamentals JSON into bronze Parquet tables."""

    price_files = glob.glob(f"{raw_root}/ingest_date=*/*/price_history.csv")
    if price_files:
        dfs = []
        for file_path in price_files:
            ticker = Path(file_path).parent.name
            ingest_date = Path(file_path).parent.parent.name.split("=")[1]
            df = (
                spark.read.option("header", True)
                .option("inferSchema", True)
                .csv(file_path)
                .withColumn("ticker", F.lit(ticker))
                .withColumn("ingest_date", F.lit(ingest_date))
            )
            dfs.append(df)

        combined = dfs[0]
        for df in dfs[1:]:
            combined = combined.unionByName(df, allowMissingColumns=True)

        out_path = f"{bronze_out}/yahoo_finance_price_history"
        combined.write.mode("overwrite").partitionBy("ingest_date").parquet(out_path)
        logger.info(f"Wrote bronze table yahoo_finance_price_history ({combined.count()} rows) -> {out_path}")
    else:
        logger.warning("No Yahoo Finance price history files found")

    fundamentals_files = glob.glob(f"{raw_root}/ingest_date=*/*/fundamentals.json")
    if fundamentals_files:
        rows = []
        for file_path in fundamentals_files:
            with open(file_path, "r") as f:
                payload = json.load(f)
            ingest_date = Path(file_path).parent.parent.name.split("=")[1]
            payload["ingest_date"] = ingest_date
            rows.append(payload)

        df = spark.createDataFrame(rows)
        out_path = f"{bronze_out}/yahoo_finance_fundamentals"
        df.write.mode("overwrite").partitionBy("ingest_date").parquet(out_path)
        logger.info(f"Wrote bronze table yahoo_finance_fundamentals ({df.count()} rows) -> {out_path}")
    else:
        logger.warning("No Yahoo Finance fundamentals files found")


def run_bronze_layer(config_path: str = "./config/config.yaml") -> None:
    spark = get_spark_session(config_path)
    import yaml

    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)["data_lake"]

    load_companies_house_bronze(
        spark,
        raw_root=f"{cfg['bronze_path']}/companies_house",
        bronze_out=f"{cfg['bronze_path']}/tables",
    )
    load_yahoo_finance_bronze(
        spark,
        raw_root=f"{cfg['bronze_path']}/yahoo_finance",
        bronze_out=f"{cfg['bronze_path']}/tables",
    )
    logger.info("Bronze layer processing complete.")


if __name__ == "__main__":
    run_bronze_layer()
