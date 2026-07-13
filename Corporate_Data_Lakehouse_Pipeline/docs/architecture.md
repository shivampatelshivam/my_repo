# Architecture

## Overview

This pipeline follows the **Medallion Architecture** (Bronze → Silver → Gold),
a standard data lakehouse pattern, applied to corporate registry data
(Companies House) and financial market data (Yahoo Finance) for 8 companies
over a 14-week analysis window.

```
                 ┌─────────────────────┐
                 │   Companies House   │
                 │   REST API          │
                 └─────────┬───────────┘
                           │  raw JSON
                 ┌─────────▼───────────┐        ┌──────────────────┐
                 │   Yahoo Finance     │        │                  │
                 │   (yfinance)        │───────▶│   BRONZE LAYER   │
                 └─────────────────────┘  raw   │  (as-received)   │
                                          CSV/   └────────┬─────────┘
                                          JSON             │ PySpark
                                                            │ schema-on-read
                                                  ┌─────────▼─────────┐
                                                  │   SILVER LAYER    │
                                                  │  cleaned, typed,  │
                                                  │  deduplicated     │
                                                  └────────┬─────────┘
                                                            │ PySpark
                                                            │ joins + aggregation
                                                  ┌─────────▼─────────┐
                                                  │    GOLD LAYER     │
                                                  │  company_360,     │
                                                  │  market_summary,  │
                                                  │  filing_activity  │
                                                  └────────┬─────────┘
                                                            │
                                                  ┌─────────▼─────────┐
                                                  │     AI LAYER       │
                                                  │  performance score  │
                                                  │  risk score         │
                                                  │  anomaly detection  │
                                                  │  SHAP explainability│
                                                  └─────────────────────┘
```

## Layer responsibilities

### 1. Ingestion (`src/ingestion/`)
- `companies_house_api.py`: pulls company profile, officers, filing history,
  and persons-with-significant-control (PSC) records for each company.
- `yahoo_finance_api.py`: pulls daily OHLCV price history and key
  fundamental ratios per ticker.
- Both clients land data **unmodified** under `data/bronze/<source>/ingest_date=YYYY-MM-DD/...`.

### 2. Bronze (`src/bronze/bronze_ingest.py`)
- Reads the raw files and loads them into partitioned Parquet tables.
- No business logic — this is "schema-on-read", preserving the raw JSON
  payload as a string column so nothing is lost if a later transformation
  rule needs revisiting.

### 3. Silver (`src/silver/silver_transform.py`)
- Parses the raw JSON into flat, typed columns.
- Applies cleaning rules: deduplication, type casting, null handling.
- Produces four tables: `company_profile`, `filing_events`, `price_history`,
  `fundamentals`.

### 4. Gold (`src/gold/gold_aggregate.py`)
- Joins silver tables into three business-ready tables:
  - `company_360`: one row per company combining registry + market + financial data.
  - `market_summary`: rolling 14-week (≈70 trading day) price/volatility statistics.
  - `filing_activity_summary`: filing frequency/recency, used as a compliance risk signal.

### 5. AI layer (`src/ai/`)
- `performance_scoring.py`: weighted composite 0–100 performance score
  (profitability, growth, momentum).
- `risk_scoring.py`: weighted composite 0–100 risk score (leverage,
  liquidity, volatility, filing compliance), with an optional path to
  train a supervised `GradientBoostingClassifier` if labelled data is
  available.
- `anomaly_detection.py`: `IsolationForest` flags companies whose
  financial/market profile is an outlier relative to the peer group.
- `explainability.py`: SHAP (SHapley Additive exPlanations) explains
  which features drove each company's risk score, producing both a
  per-company SHAP value table and a global feature-importance chart.

## Orchestration

`src/pipeline_runner.py` runs all five stages in order, or a single stage
via `--stage {ingest,bronze,silver,gold,ai}`. See the root `README.md` for
usage examples.

## Design decisions worth calling out in your report

- **Why a heuristic risk score by default?** A real supervised classifier
  needs labelled outcomes (e.g. "went insolvent within 12 months"), which
  doesn't exist for 8 large, currently-solvent listed companies. The
  transparent weighted score is defensible, auditable, and still gets
  explained with SHAP via a surrogate model — this is a common approach
  when ground-truth labels are unavailable.
- **Why Isolation Forest for anomaly detection?** It doesn't require
  labelled anomalies, scales to a small peer group, and is robust to the
  mixed-scale features (ratios, percentages, volatility) present here.
- **Why 14-week rolling windows?** Matches the project's 14-week
  timeline and gives a stable enough sample of trading days (~70) to
  compute meaningful volatility without needing years of history.
