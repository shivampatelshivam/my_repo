"""
Client for pulling raw company registry data from the UK Companies House API.

Docs: https://developer-specs.company-information.service.gov.uk/

The Companies House API uses HTTP Basic Auth where the API key is the
username and the password is left blank.
"""

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import requests
import yaml
from dotenv import load_dotenv
from tenacity import retry, stop_after_attempt, wait_exponential

from src.utils.logger import get_logger

load_dotenv()
logger = get_logger(__name__)


class CompaniesHouseClient:
    def __init__(self, config_path: str = "./config/config.yaml"):
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)

        self.base_url = config["apis"]["companies_house"]["base_url"]
        self.api_key = os.environ.get("COMPANIES_HOUSE_API_KEY")

        if not self.api_key:
            logger.warning(
                "COMPANIES_HOUSE_API_KEY is not set. Set it in your .env file "
                "or export it as an environment variable before running ingestion."
            )

    @retry(stop=stop_after_attempt(4), wait=wait_exponential(multiplier=1, min=2, max=20))
    def _get(self, path: str) -> dict:
        url = f"{self.base_url}{path}"
        response = requests.get(url, auth=(self.api_key, ""), timeout=30)

        if response.status_code == 429:
            # Respect the rate limit reset header when present.
            reset_in = int(response.headers.get("Retry-After", 5))
            logger.warning(f"Rate limited by Companies House API, sleeping {reset_in}s")
            time.sleep(reset_in)
            response.raise_for_status()

        response.raise_for_status()
        return response.json()

    def get_company_profile(self, company_number: str) -> dict:
        """Fetch the core company profile record."""
        return self._get(f"/company/{company_number}")

    def get_officers(self, company_number: str) -> dict:
        """Fetch the list of registered officers/directors."""
        return self._get(f"/company/{company_number}/officers")

    def get_filing_history(self, company_number: str, items_per_page: int = 50) -> dict:
        """Fetch recent filing history (annual accounts, confirmation statements, etc.)."""
        return self._get(
            f"/company/{company_number}/filing-history?items_per_page={items_per_page}"
        )

    def get_persons_with_significant_control(self, company_number: str) -> dict:
        """Fetch persons with significant control (PSC) data, used for risk signals."""
        return self._get(f"/company/{company_number}/persons-with-significant-control")


def ingest_companies_house(
    companies_config_path: str = "./config/companies.yaml",
    output_root: str = "./data/bronze/companies_house",
) -> None:
    """
    Pull raw JSON for every company listed in companies.yaml and land it
    untouched (as-received) in the bronze layer, one folder per company
    and record type. Bronze data is intentionally raw/unflattened.
    """
    with open(companies_config_path, "r") as f:
        companies = yaml.safe_load(f)["companies"]

    client = CompaniesHouseClient()
    run_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    for company in companies:
        number = company["company_number"]
        name = company["name"]
        logger.info(f"Ingesting Companies House data for {name} ({number})")

        out_dir = Path(output_root) / f"ingest_date={run_date}" / number
        out_dir.mkdir(parents=True, exist_ok=True)

        endpoints = {
            "profile": client.get_company_profile,
            "officers": client.get_officers,
            "filing_history": client.get_filing_history,
            "psc": client.get_persons_with_significant_control,
        }

        for record_type, fetch_fn in endpoints.items():
            try:
                payload = fetch_fn(number)
                payload["_ingested_at"] = datetime.now(timezone.utc).isoformat()
                payload["_source_company_name"] = name
                with open(out_dir / f"{record_type}.json", "w") as f:
                    json.dump(payload, f, indent=2)
            except requests.HTTPError as exc:
                logger.error(f"Failed to fetch {record_type} for {number}: {exc}")

    logger.info("Companies House ingestion complete.")


if __name__ == "__main__":
    ingest_companies_house()
