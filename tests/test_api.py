"""API contract tests, run against the exported champion model in serving/model/.

    pytest tests/        (after python pipeline.py)
"""

import importlib
import json
import sys
from pathlib import Path

import joblib
import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "serving" / "model"


@pytest.fixture()
def api(tmp_path, monkeypatch):
    """A fresh app instance that logs to a temporary file."""
    monkeypatch.setenv("MODEL_DIR", str(MODEL_DIR))
    monkeypatch.setenv("PREDICTION_LOG", str(tmp_path / "predictions.jsonl"))
    monkeypatch.syspath_prepend(str(ROOT / "serving"))
    sys.modules.pop("app", None)
    app_module = importlib.import_module("app")
    return TestClient(app_module.app), tmp_path / "predictions.jsonl"


def read_log(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_health_reports_the_registered_version(api):
    client, _ = api
    info = json.loads((MODEL_DIR / "model_info.json").read_text())
    body = client.get("/health").json()
    assert body["semver"] == info["semver"] and body["threshold"] == info["threshold"]


def test_predictions_match_the_exported_model(api):
    client, log = api
    urls = ["https://www.example.com", "http://secure-login-paypa1.com.verify-account.info/signin"]
    body = client.post("/predict", json={"urls": urls}, headers={"X-Batch-Id": "test"}).json()
    expected = joblib.load(MODEL_DIR / "model.joblib").predict_proba(urls)[:, 1]
    for prediction, score in zip(body["predictions"], expected):
        assert prediction["phishing_probability"] == pytest.approx(score, abs=1e-12)
        assert prediction["is_phishing"] == (score >= body["threshold"])
    assert [record["status"] for record in read_log(log)] == ["accepted", "accepted"]


def test_over_length_url_is_rejected_but_others_are_scored(api):
    client, log = api
    body = client.post("/predict", json={"urls": ["https://www.example.com", "a" * 3000]}).json()
    assert body["predictions"][0]["error"] is None
    assert body["predictions"][1]["error"] == "url_too_long"
    assert [record["status"] for record in read_log(log)] == ["accepted", "rejected"]


def test_changed_request_schema_is_refused_and_logged(api):
    client, log = api
    response = client.post("/predict", json={"links": ["https://www.example.com"] * 3})
    assert response.status_code == 422
    [record] = read_log(log)
    assert record["status"] == "rejected" and record["items"] == 3
