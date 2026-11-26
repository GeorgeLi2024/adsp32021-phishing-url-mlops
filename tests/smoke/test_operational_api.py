"""Operational request logs are written through the prediction API boundary."""

import importlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pytest
from fastapi.testclient import TestClient


ROOT = Path(__file__).resolve().parents[2]


class DeterministicModel:
    """A fixed output model for API behavior tests, with no training or model calls."""

    def predict_proba(self, urls):
        """Return the same fixed legitimate and phishing probabilities for every URL."""
        return np.tile(np.array([[0.85, 0.15]]), (len(urls), 1))


@pytest.fixture()
def api(tmp_path, monkeypatch):
    """Load the API with a deterministic model and isolated prediction logs."""
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "model_info.json").write_text(json.dumps({
        "registered_model": "deterministic-test-double",
        "registry_version": 1,
        "alias": "champion",
        "semver": "0.0.1",
        "candidate": "deterministic",
        "data_version": 1,
        "threshold": 0.5,
        "max_url_length": 2048,
        "max_urls_per_request": 1000,
    }))
    prediction_log = tmp_path / "logs" / "predictions.jsonl"
    monkeypatch.setenv("MODEL_DIR", str(model_dir))
    monkeypatch.setenv("PREDICTION_LOG", str(prediction_log))
    monkeypatch.setattr(joblib, "load", lambda _: DeterministicModel())
    monkeypatch.syspath_prepend(str(ROOT / "serving"))
    sys.modules.pop("app", None)
    client = TestClient(importlib.import_module("app").app)
    yield client, prediction_log
    sys.modules.pop("app", None)


def json_lines(path):
    """Read every nonempty JSON-lines record from an API log."""
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def test_prediction_requests_are_journalled_once_in_system_windows(api):
    """Responses, returned scores and both journals share stable per-item ids."""
    client, prediction_log = api
    response = client.post(
        "/predict",
        json={"urls": ["https://example.test/", "x" * 3000]},
        headers={"X-Batch-Id": "synthetic-demo"},
    )
    assert response.status_code == 200
    predictions = response.json()["predictions"]
    prediction_ids = [row["prediction_id"] for row in predictions]
    assert len(set(prediction_ids)) == len(prediction_ids)
    assert all(re.fullmatch(r"[0-9a-f]{32}", value) for value in prediction_ids)
    assert predictions[0]["error"] is None and predictions[0]["phishing_probability"] == 0.15
    assert predictions[1]["error"] == "url_too_long"

    raw_records = json_lines(prediction_log)
    operational_dir = prediction_log.parent / "operational"
    operational_paths = sorted(operational_dir.glob("live-*.jsonl"))
    assert len(raw_records) == len(predictions) == 2
    assert len(operational_paths) == 1
    assert re.fullmatch(r"live-\d{8}T\d{4}Z\.jsonl", operational_paths[0].name)
    operational_records = json_lines(operational_paths[0])
    assert len(operational_records) == len(predictions)
    for prediction_id in prediction_ids:
        raw_matches = [row for row in raw_records if row.get("prediction_id") == prediction_id]
        operational_matches = [row for row in operational_records if row.get("prediction_id") == prediction_id]
        assert len(raw_matches) == 1
        assert len(operational_matches) == 1
        assert raw_matches[0]["batch"] == "synthetic-demo"
        assert operational_matches[0]["batch"] == operational_paths[0].stem
        assert raw_matches[0]["url"] == operational_matches[0]["url"]
        assert raw_matches[0]["score"] == operational_matches[0]["score"]

    rejected = client.post("/predict", json={"links": ["one", "two"]})
    assert rejected.status_code == 422
    raw_rejected = [row for row in json_lines(prediction_log) if str(row.get("reason") or "").startswith("schema:")]
    operational_rejected = [row for row in json_lines(operational_paths[0]) if str(row.get("reason") or "").startswith("schema:")]
    assert len(raw_rejected) == len(operational_rejected) == 1
    assert raw_rejected[0]["items"] == operational_rejected[0]["items"] == 2
    assert "prediction_id" not in raw_rejected[0]
    assert "prediction_id" not in operational_rejected[0]
    assert operational_rejected[0]["batch"] == operational_paths[0].stem


def test_closed_window_reader_returns_only_complete_windows_oldest_first(tmp_path, monkeypatch):
    """The reader holds the current five-minute file until its window closes."""
    from phishing import traffic

    class FixedDateTime(datetime):
        """Replace wall time with a deterministic UTC instant for boundary checks."""

        current = datetime(2026, 11, 21, 23, 57, tzinfo=timezone.utc)

        @classmethod
        def now(cls, tz=None):
            """Return the configured test instant in the requested timezone."""
            if tz is None:
                return cls.current.replace(tzinfo=None)
            return cls.current.astimezone(tz)

    monkeypatch.setattr(traffic, "datetime", FixedDateTime)
    current_window = tmp_path / "live-20261121T2355Z.jsonl"
    older_window = tmp_path / "live-20261121T2350Z.jsonl"
    future_window = tmp_path / "live-20261122T0000Z.jsonl"
    older_window.write_text('{"prediction_id":"older"}\n')
    current_window.write_text('{"prediction_id":"current"}\n')
    future_window.write_text('{"prediction_id":"future"}\n')
    (tmp_path / "live-not-a-window.jsonl").write_text('{"prediction_id":"malformed"}\n')

    assert traffic.closed_window_logs(tmp_path) == [older_window]

    FixedDateTime.current = datetime(2026, 11, 22, 0, 0, tzinfo=timezone.utc)
    assert traffic.closed_window_logs(tmp_path) == [older_window, current_window]
