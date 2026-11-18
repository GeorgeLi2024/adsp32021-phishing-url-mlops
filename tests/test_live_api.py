"""Live tests of the deployed API container.

    API_URL=http://localhost:8000 pytest tests/test_live_api.py

scripts/run_all.sh runs these inside the stack, after the API container is up. They check
the contract the monitoring depends on: the model identity in /health, a score and a flag
for every URL, an error (not a crash) for URLs that cannot be scored, and a refusal with
HTTP 422 for a changed request schema.
"""

import json
import os
from pathlib import Path

import httpx
import pytest

API_URL = os.environ.get("API_URL", "http://localhost:8000")
BATCH = {"X-Batch-Id": "pytest_live"}     # not a production batch: the monitoring never marks it ready
LOG = Path(os.environ.get("PHISHING_RUNTIME_DIR", Path(__file__).resolve().parent.parent / ".runtime")) \
    / "logs" / "predictions.jsonl"


@pytest.fixture(scope="module")
def client():
    """An HTTP client for the running container."""
    with httpx.Client(base_url=API_URL, timeout=120) as session:
        yield session


def test_health_names_the_registered_champion(client):
    """/health says which registry version and semantic version this container serves."""
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["registered_model"] == "phishing-url-classifier"
    assert body["alias"] == "champion" and body["semver"].count(".") == 2
    assert 0 < body["threshold"] < 1 and body["data_version"] in (1, 2)


def test_every_url_gets_a_probability_and_a_flag(client):
    """Two URLs in, two predictions out, probability in [0, 1], flag consistent with the threshold."""
    urls = ["https://www.wikipedia.org", "http://paypal.com.account-verify.example.ru/login.php"]
    response = client.post("/predict", json={"urls": urls}, headers=BATCH)
    assert response.status_code == 200
    body = response.json()
    assert [p["url"] for p in body["predictions"]] == urls
    for prediction in body["predictions"]:
        assert 0.0 <= prediction["phishing_probability"] <= 1.0 and prediction["error"] is None
        assert prediction["is_phishing"] == (prediction["phishing_probability"] >= body["threshold"])


def test_unscorable_urls_return_an_error_and_do_not_stop_the_others(client):
    """An empty URL and an over-long URL are reported; the valid URL in the same request is scored."""
    urls = ["https://www.example.com", "   ", "a" * 3000]
    predictions = client.post("/predict", json={"urls": urls}, headers=BATCH).json()["predictions"]
    assert predictions[0]["error"] is None and predictions[0]["phishing_probability"] is not None
    assert predictions[1]["error"] == "empty_url" and predictions[1]["phishing_probability"] is None
    assert predictions[2]["error"] == "url_too_long" and predictions[2]["is_phishing"] is None


def test_changed_request_schema_is_refused_with_422(client):
    """A client that renames the field (what the schema_change batch does) is refused."""
    response = client.post("/predict", json={"links": ["https://www.example.com"] * 3}, headers=BATCH)
    assert response.status_code == 422


def test_an_extra_field_is_refused(client):
    """Unknown fields are not ignored: a changed contract must be noticed."""
    response = client.post("/predict", json={"urls": ["https://www.example.com"], "extra": 1}, headers=BATCH)
    assert response.status_code == 422


def test_request_size_limits(client):
    """0 and 1,001 URLs are refused; 1,000 are accepted."""
    assert client.post("/predict", json={"urls": []}, headers=BATCH).status_code == 422
    assert client.post("/predict", json={"urls": ["https://a.com"] * 1001}, headers=BATCH).status_code == 422
    assert client.post("/predict", json={"urls": ["https://a.com"] * 1000}, headers=BATCH).status_code == 200


def test_inputs_are_written_to_the_prediction_log_with_the_batch_id(client):
    """The monitoring reads this log: every input, accepted or rejected, appears under its batch."""
    client.post("/predict", json={"urls": ["https://www.log-check.example.com", ""]}, headers=BATCH)
    if not LOG.exists():
        pytest.skip(f"{LOG} is not visible from this process")
    records = [json.loads(line) for line in LOG.read_text().splitlines()[-200:]]
    mine = [r for r in records if r["batch"] == "pytest_live" and r["url"] in ("https://www.log-check.example.com", "")]
    assert {r["status"] for r in mine} == {"accepted", "rejected"}
    assert all(r["latency_ms"] >= 0 and r["model_semver"] for r in mine)
