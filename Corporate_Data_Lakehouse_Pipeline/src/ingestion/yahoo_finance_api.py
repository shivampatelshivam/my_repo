"""
Client for pulling raw market data from Yahoo Finance via the `yfinance`
library. Lands daily OHLCV price history plus key company financial
statistics as raw, unflattened JSON/CSV in the bronze layer.
"""

import json
from datetime import datetime, timezone
from pathlib import Path

import yaml
import yfinance as yf

from src.utils.logger import get_logger

logger = get_logger(__name__)


def _fetch_price_history(ticker: str, period: str, interval: str):
    ticker_obj = yf.Ticker(ticker)
    history = ticker_obj.history(period=period, interval=interval)
    history = history.reset_index()
    return history, ticker_obj


def _fetch_fundamentals(ticker_obj: yf.Ticker) -> dict:
    """Pull a handful of fundamental fields used later for risk/performance scoring."""
    info = ticker_obj.info or {}
    keys_of_interest = [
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
        "sector",
        "industry",
    ]
    return {k: info.get(k) for k in keys_of_interest}


def ingest_yahoo_finance(
    companies_config_path: str = "./config/companies.yaml",
    config_path: str = "./config/config.yaml",
    output_root: str = "./data/bronze/yahoo_finance",
) -> None:
    """
    Pull raw price history + fundamentals for every ticker listed in
    companies.yaml and land it in the bronze layer.
    """
    with open(companies_config_path, "r") as f:
        companies = yaml.safe_load(f)["companies"]
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)["apis"]["yahoo_finance"]

    run_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    for company in companies:
        ticker = company["ticker"]
        name = company["name"]
        logger.info(f"Ingesting Yahoo Finance data for {name} ({ticker})")

        out_dir = Path(output_root) / f"ingest_date={run_date}" / ticker
        out_dir.mkdir(parents=True, exist_ok=True)

        try:
            history_df, ticker_obj = _fetch_price_history(
                ticker, cfg["history_period"], cfg["history_interval"]
            )
            history_df.to_csv(out_dir / "price_history.csv", index=False)

            fundamentals = _fetch_fundamentals(ticker_obj)
            fundamentals["_ingested_at"] = datetime.now(timezone.utc).isoformat()
            fundamentals["_ticker"] = ticker
            fundamentals["_company_name"] = name
            with open(out_dir / "fundamentals.json", "w") as f:
                json.dump(fundamentals, f, indent=2, default=str)

        except Exception as exc:  # yfinance raises various error types
            logger.error(f"Failed to fetch Yahoo Finance data for {ticker}: {exc}")

    logger.info("Yahoo Finance ingestion complete.")


if __name__ == "__main__":
    ingest_yahoo_finance()
