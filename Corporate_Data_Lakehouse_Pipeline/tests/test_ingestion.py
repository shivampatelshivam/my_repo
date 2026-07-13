"""
Tests for the ingestion clients. Live network calls are mocked out so
these tests run offline and don't burn API rate limits.
"""

from unittest.mock import MagicMock, patch

import pytest

from src.ingestion.companies_house_api import CompaniesHouseClient


@pytest.fixture
def client(tmp_path, monkeypatch):
    config_content = """
apis:
  companies_house:
    base_url: "https://api.company-information.service.gov.uk"
"""
    config_file = tmp_path / "config.yaml"
    config_file.write_text(config_content)
    monkeypatch.setenv("COMPANIES_HOUSE_API_KEY", "dummy_key")
    return CompaniesHouseClient(config_path=str(config_file))


def test_client_reads_api_key_from_env(client):
    assert client.api_key == "dummy_key"


@patch("src.ingestion.companies_house_api.requests.get")
def test_get_company_profile_calls_expected_url(mock_get, client):
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {"company_name": "Test Co"}
    mock_response.raise_for_status.return_value = None
    mock_get.return_value = mock_response

    result = client.get_company_profile("12345678")

    called_url = mock_get.call_args[0][0]
    assert "12345678" in called_url
    assert result["company_name"] == "Test Co"


@patch("src.ingestion.companies_house_api.requests.get")
def test_get_filing_history_includes_pagination_param(mock_get, client):
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {"items": []}
    mock_response.raise_for_status.return_value = None
    mock_get.return_value = mock_response

    client.get_filing_history("12345678", items_per_page=25)

    called_url = mock_get.call_args[0][0]
    assert "items_per_page=25" in called_url
