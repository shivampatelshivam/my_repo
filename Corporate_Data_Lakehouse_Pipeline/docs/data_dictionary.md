# Data Dictionary

## Silver tables

### `company_profile`
| Column | Type | Description |
|---|---|---|
| company_number | string | Companies House registration number (join key) |
| company_name | string | Registered company name |
| company_status | string | e.g. active, dissolved |
| company_type | string | Legal entity type (e.g. plc) |
| date_of_creation | date | Incorporation date |
| jurisdiction | string | Registered jurisdiction |
| accounts_next_due | date | Next accounts filing due date |
| last_accounts_made_up_to | date | Period end of last filed accounts |
| confirmation_statement_overdue | boolean | Compliance flag |

### `filing_events`
| Column | Type | Description |
|---|---|---|
| company_number | string | Join key |
| filing_category | string | e.g. accounts, confirmation-statement |
| filing_type | string | Specific filing type code |
| filing_date | date | Date filed |
| filing_description | string | Human-readable description |

### `price_history`
| Column | Type | Description |
|---|---|---|
| ticker | string | Yahoo Finance ticker (join key) |
| trade_date | date | Trading day |
| open_price / high_price / low_price / close_price | double | OHLC prices |
| volume | long | Shares traded |
| daily_return | double | (close_t − close_t-1) / close_t-1 |

### `fundamentals`
| Column | Type | Description |
|---|---|---|
| _ticker | string | Join key |
| marketCap | double | Market capitalisation |
| trailingPE / forwardPE | double | Price-to-earnings ratios |
| priceToBook | double | Price-to-book ratio |
| debtToEquity | double | Leverage ratio |
| returnOnEquity / returnOnAssets | double | Profitability ratios |
| revenueGrowth | double | YoY revenue growth |
| grossMargins / operatingMargins / profitMargins | double | Margin ratios |
| currentRatio / quickRatio | double | Liquidity ratios |
| beta | double | Market volatility relative to index |
| dividendYield | double | Annual dividend yield |
| sector / industry | string | Classification |

## Gold tables

### `company_360`
One row per company. Joins `company_profile` + `fundamentals` +
`market_summary` + `filing_activity_summary` on company_number/ticker.

### `market_summary`
| Column | Type | Description |
|---|---|---|
| ticker | string | Join key |
| as_of_date | date | Latest trading date in the window |
| latest_close_price | double | Most recent close |
| rolling_14w_avg_close | double | 70-trading-day rolling average close |
| rolling_14w_volatility | double | 70-trading-day rolling stddev of daily returns |
| rolling_14w_avg_volume | double | 70-trading-day rolling average volume |
| avg_daily_return | double | Mean daily return over full history pulled |

### `filing_activity_summary`
| Column | Type | Description |
|---|---|---|
| company_number | string | Join key |
| total_filings | long | Count of filing events |
| most_recent_filing_date | date | Latest filing |
| distinct_filing_categories | long | Variety of filing types |
| days_since_last_filing | long | Recency signal used in risk scoring |

## AI output tables (`data/gold/ai_outputs/`)

| File | Description |
|---|---|
| performance_scores.csv | company_number, company_name, performance_score (0-100), performance_tier |
| risk_scores.csv | company_number, company_name, risk_score (0-100), risk_tier |
| anomaly_flags.csv | company_number, company_name, anomaly_score (0-100), is_anomaly |
| xai/risk_shap_values.csv | Per-company, per-feature SHAP contribution to the risk score |
| xai/risk_shap_summary.png | Global feature-importance bar chart |
