"""API contract against a tiny stand-in model (runs in CI before the real pipeline).

The real container is tested live by tests/test_live_api.py; this runs the same FastAPI
app in-process, so a broken request schema or log format fails the fast checks job
instead of the 50-minute pipeline job.
"""

import importlib
import json
import sys
from pathlib import Path

import joblib
import pytest
from fastapi.testclient import TestClient
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture()
def api(tmp_path, monkeypatch):
    """The app loaded with a stand-in pipeline, logging to a temporary file."""
    urls = ["https://www.example.com", "https://www.wikipedia.org", "http://evil-login.ru/verify/1",
            "http://paypa1.example.ru/signin.php"]
    model = Pipeline([("tfidf", TfidfVectorizer(analyzer="char", ngram_range=(2, 3))),
                      ("classifier", LogisticRegression())]).fit(urls, [0, 0, 1, 1])
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    joblib.dump(model, model_dir / "model.joblib")
    (model_dir / "model_info.json").write_text(json.dumps({
        "registered_model": "stand-in", "registry_version": 1, "alias": "champion", "semver": "0.0.1",
        "candidate": "logistic", "data_version": 1, "threshold": 0.5, "max_url_length": 2048,
        "max_urls_per_request": 1000}))
    monkeypatch.setenv("MODEL_DIR", str(model_dir))
    monkeypatch.setenv("PREDICTION_LOG", str(tmp_path / "predictions.jsonl"))
    monkeypatch.syspath_prepend(str(ROOT / "serving"))
    sys.modules.pop("app", None)
    return TestClient(importlib.import_module("app").app), tmp_path / "predictions.jsonl"


def read_log(path):
    """The prediction log as a list of records."""
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_health_reports_the_model_identity(api):
    """Registry version, semantic version, data version and threshold are in /health."""
    client, _ = api
    body = client.get("/health").json()
    assert body["semver"] == "0.0.1" and body["threshold"] == 0.5 and body["data_version"] == 1


def test_predictions_are_logged_with_batch_and_latency(api):
    """Every input is logged once, with the batch from the header and the request latency."""
    client, log = api
    response = client.post("/predict", json={"urls": ["https://www.example.com", "a" * 3000]},
                           headers={"X-Batch-Id": "demo"})
    assert [p["error"] for p in response.json()["predictions"]] == [None, "url_too_long"]
    records = read_log(log)
    assert [r["status"] for r in records] == ["accepted", "rejected"]
    assert {r["batch"] for r in records} == {"demo"} and all("latency_ms" in r for r in records)


def test_changed_schema_is_refused_and_counted_in_the_log(api):
    """A renamed field gives 422 and one log line that stands for all the inputs it carried."""
    client, log = api
    assert client.post("/predict", json={"links": ["https://www.example.com"] * 3}).status_code == 422
    [record] = read_log(log)
    assert record["status"] == "rejected" and record["items"] == 3
