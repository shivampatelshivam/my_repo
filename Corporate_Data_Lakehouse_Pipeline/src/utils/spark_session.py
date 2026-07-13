"""
Utility for creating a shared SparkSession used across the bronze, silver
and gold layers of the pipeline.
"""

import yaml
from pyspark.sql import SparkSession


def load_config(config_path: str = "./config/config.yaml") -> dict:
    """Load the main pipeline YAML config file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def get_spark_session(config_path: str = "./config/config.yaml") -> SparkSession:
    """
    Build (or fetch an existing) SparkSession configured from config.yaml.

    Using getOrCreate() means the same session is reused across bronze,
    silver, and gold steps when run in the same process, which avoids the
    overhead of starting a new JVM per stage.
    """
    config = load_config(config_path)
    spark_cfg = config.get("spark", {})

    builder = (
        SparkSession.builder.appName(spark_cfg.get("app_name", "CorporateDataLakehousePipeline"))
        .master(spark_cfg.get("master", "local[*]"))
        .config("spark.sql.shuffle.partitions", str(spark_cfg.get("shuffle_partitions", 8)))
        .config("spark.sql.session.timeZone", "UTC")
    )

    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    return spark
