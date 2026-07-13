# Corporate Data Lakehouse Pipeline

An end-to-end data engineering project that builds a modern lakehouse pipeline
integrating corporate registry and financial market data. The system ingests
data from the **Companies House** and **Yahoo Finance** APIs, processes it
using **PySpark**, and organises it into **Bronze, Silver, and Gold** layers
(Medallion Architecture) for analytics and reporting.

The pipeline covers **8 companies** over a **14-week** project timeline, and
extends the core lakehouse with an AI layer that adds:
- **Company performance scoring**
- **Company risk scoring**
- **Explainable AI (XAI)** via SHAP
- **Anomaly detection** across the peer group

See [`docs/architecture.md`](docs/architecture.md) for the full architecture
diagram and design rationale, and [`docs/data_dictionary.md`](docs/data_dictionary.md)
for column-level table definitions.

## Project structure

```
Corporate_Data_Lakehouse_Pipeline/
├── config/
│   ├── config.yaml           # pipeline settings (paths, Spark, API, model config)
│   └── companies.yaml        # the 8 companies tracked (name, company_number, ticker)
├── src/
│   ├── ingestion/
│   │   ├── companies_house_api.py   # Companies House API client
│   │   └── yahoo_finance_api.py     # Yahoo Finance client (yfinance)
│   ├── bronze/
│   │   └── bronze_ingest.py         # raw -> bronze Parquet tables
│   ├── silver/
│   │   └── silver_transform.py      # bronze -> cleaned, typed silver tables
│   ├── gold/
│   │   └── gold_aggregate.py        # silver -> company_360 & business aggregates
│   ├── ai/
│   │   ├── performance_scoring.py   # weighted composite performance score
│   │   ├── risk_scoring.py          # weighted risk score + optional supervised model
│   │   ├── anomaly_detection.py     # Isolation Forest peer-group anomaly flags
│   │   └── explainability.py        # SHAP-based XAI for the risk model
│   ├── utils/
│   │   ├── spark_session.py
│   │   └── logger.py
│   └── pipeline_runner.py           # orchestrates all 5 stages end-to-end
├── tests/                    # pytest unit tests (13 tests, run offline)
├── docs/
│   ├── architecture.md
│   └── data_dictionary.md
├── data/                     # bronze/silver/gold data lake (gitignored)
├── requirements.txt
├── .env.example
└── .gitignore
```

## Setup

```bash
# 1. Clone and enter the repo
git clone https://github.com/maheshshende-data/Corporate_Data_Lakehouse_Pipeline.git
cd Corporate_Data_Lakehouse_Pipeline

# 2. Create a virtual environment
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure your Companies House API key
cp .env.example .env
# edit .env and paste your free key from
# https://developer.company-information.service.gov.uk/
```

> **Note on Java/Spark:** PySpark requires Java 8/11/17 installed locally.
> If `pyspark` fails to start, install a JDK (e.g. `sudo apt install openjdk-17-jdk`
> on Ubuntu, or `brew install openjdk@17` on macOS) and ensure `JAVA_HOME` is set.

## Running the pipeline

Run everything end-to-end:

```bash
python -m src.pipeline_runner
```

Or run a single stage at a time (useful while developing/debugging):

```bash
python -m src.pipeline_runner --stage ingest   # pull raw data from both APIs
python -m src.pipeline_runner --stage bronze   # raw -> bronze Parquet
python -m src.pipeline_runner --stage silver   # bronze -> cleaned silver tables
python -m src.pipeline_runner --stage gold     # silver -> company_360 & aggregates
python -m src.pipeline_runner --stage ai       # performance/risk/anomaly/XAI
```

Outputs land in:
- `data/bronze/` — raw + bronze Parquet tables
- `data/silver/` — cleaned, typed tables
- `data/gold/` — `company_360`, `market_summary`, `filing_activity_summary`
- `data/gold/ai_outputs/` — `performance_scores.csv`, `risk_scores.csv`,
  `anomaly_flags.csv`, and `xai/risk_shap_values.csv` + `xai/risk_shap_summary.png`

## Running tests

```bash
pip install pytest
PYTHONPATH=. pytest tests/ -v
```

All 13 tests run offline (no live API calls, no external Spark cluster needed)
and validate the ingestion client request-building, the AI scoring logic, and
key silver-layer parsing assumptions.

## Customising the company universe

Edit `config/companies.yaml` to point at the 8 companies your project
actually targets — replace the placeholder `company_number` / `ticker` pairs
with the real ones. `company_number` must be a valid Companies House
registration number, and `ticker` must be a valid Yahoo Finance symbol
(include the exchange suffix, e.g. `.L` for London-listed stocks).

## What was missing before this update

The original repository contained only a `README.md` describing the project's
intent — no source code, configuration, tests, or documentation existed. This
update adds the full implementation: ingestion clients, the Bronze/Silver/Gold
PySpark pipeline, the AI scoring + XAI + anomaly detection layer, an
orchestrator, a test suite, and supporting docs/config.
