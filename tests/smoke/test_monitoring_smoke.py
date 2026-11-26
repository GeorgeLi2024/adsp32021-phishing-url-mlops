"""The Evidently code of phishing/monitoring.py on 200 synthetic URLs (runs in CI, seconds).

In the real pipeline this code first runs about 45 minutes in, after training and the batch
upload. Here `check_batch` runs against a stand-in reference and a stand-in prediction log, so
a call that does not match the pinned Evidently release fails the fast checks job: a normal
batch, a batch whose inputs were all refused (no URL values at all), and a labelled batch.
"""

import json

import numpy as np
import pandas as pd
import pytest

from phishing import config, monitoring
from phishing.features import url_features


def synthetic_urls(n, seed):
    """Half legitimate and half phishing-looking URLs with 0/1 labels (1 = phishing)."""
    rng = np.random.default_rng(seed)
    urls, labels = [], []
    for i in range(n):
        word = f"site{rng.integers(1000)}"
        if i % 2 == 0:
            urls.append(f"https://www.{word}.com")
            labels.append(0)
        else:
            urls.append(f"http://{word}-secure-login.example.ru/verify/{rng.integers(10**6)}.php")
            labels.append(1)
    return urls, np.array(labels)


def scores_for(labels, seed):
    """Stand-in model scores: high for phishing, low otherwise, with noise."""
    rng = np.random.default_rng(seed)
    return np.clip(0.5 + (labels - 0.5) * 0.8 + rng.normal(0, 0.08, len(labels)), 0, 1)


@pytest.fixture()
def stack(tmp_path, monkeypatch):
    """A reference like the one exported at training time, an empty log, a temporary workspace."""
    monkeypatch.setattr(config, "WORKSPACE_DIR", tmp_path / "workspace")
    monkeypatch.setattr(config, "MONITORING_REPORTS_DIR", tmp_path / "reports")
    monkeypatch.setattr(config, "LABELS_DIR", tmp_path / "labels")
    monkeypatch.setattr(monitoring, "SUMMARY_FILE", tmp_path / "reports" / "monitoring_summary.csv")
    urls, labels = synthetic_urls(400, seed=1)
    reference = url_features(urls)
    reference["score"] = scores_for(labels, 2)
    reference["flagged"] = (reference["score"] >= 0.5).astype(int)
    reference[config.TARGET] = labels
    reference["rejected"] = 0.0
    baseline = {"precision": 0.99, "recall": 0.97}
    workspace, project = monitoring.open_project()
    return reference, baseline, workspace, project, tmp_path


def accepted_log(batch, urls, scores):
    """Prediction-log rows for requests the API scored."""
    return pd.DataFrame({"batch": batch, "items": 1, "url": urls, "score": scores,
                         "flagged": [bool(s >= 0.5) for s in scores], "status": "accepted"})


def test_a_normal_batch_is_checked_and_summarised(stack):
    """Drift, service and score checks run on a batch of the same kind as the reference."""
    reference, baseline, workspace, project, tmp_path = stack
    urls, labels = synthetic_urls(200, seed=3)
    log = accepted_log("clean_test", urls, scores_for(labels, 4))
    alerts = monitoring.check_batch("clean_test", log, reference, baseline, workspace, project)
    assert not [a for a in alerts if "rejected" in a["check"].lower()]
    summary = pd.read_csv(tmp_path / "reports" / "monitoring_summary.csv").set_index("batch")
    assert summary.loc["clean_test", "inputs"] == 200 and summary.loc["clean_test", "alerts"] == len(alerts)
    assert (tmp_path / "reports" / "clean_test.html").exists()


def test_a_batch_refused_for_its_schema_raises_the_rejected_share_alert(stack):
    """One log line stands for 200 refused inputs without any URL: the rejected share is 100%."""
    reference, baseline, workspace, project, tmp_path = stack
    log = pd.DataFrame([{"batch": "schema_change", "items": 200, "url": None, "score": None, "flagged": None,
                         "status": "rejected"}])
    alerts = monitoring.check_batch("schema_change", log, reference, baseline, workspace, project)
    assert any("rejected" in a["check"].lower() for a in alerts)
    summary = pd.read_csv(tmp_path / "reports" / "monitoring_summary.csv").set_index("batch")
    assert summary.loc["schema_change", "inputs"] == 200 and summary.loc["schema_change", "rejected_share"] == 1.0


def test_a_labelled_batch_gets_precision_and_recall(stack):
    """When the labels have arrived, precision and recall are checked against the baseline."""
    reference, baseline, workspace, project, tmp_path = stack
    urls, labels = synthetic_urls(200, seed=5)
    log = accepted_log("attacker_adaptation", urls, scores_for(labels, 6))
    config.LABELS_DIR.mkdir(parents=True)
    pd.DataFrame({"url": urls, config.TARGET: labels}).to_parquet(config.LABELS_DIR / "attacker_adaptation.parquet")
    monitoring.check_batch("attacker_adaptation", log, reference, baseline, workspace, project)
    summary = pd.read_csv(tmp_path / "reports" / "monitoring_summary.csv").set_index("batch")
    assert 0.0 <= summary.loc["attacker_adaptation", "recall"] <= 1.0 and 0.0 <= summary.loc["attacker_adaptation", "precision"] <= 1.0


@pytest.fixture()
def operational_stack(stack, monkeypatch):
    """Run the scheduler's real monitor with isolated operational and demo state."""
    reference, baseline, _, _, tmp_path = stack
    logs = tmp_path / "live_logs"
    live = tmp_path / "operational"
    logs.mkdir()
    (live / "labels").mkdir(parents=True)
    monkeypatch.setattr(config, "OPERATIONAL_LOG_DIR", logs, raising=False)
    monkeypatch.setattr(config, "OPERATIONAL_STATE_DIR", live, raising=False)
    monkeypatch.setattr(config, "READY_DIR", tmp_path / "ready")
    monkeypatch.setattr(monitoring, "MONITORED_FILE", tmp_path / "monitored.json")
    monkeypatch.setattr(monitoring, "LAST_RUN_FILE", tmp_path / "last_run.json")
    monkeypatch.setattr(monitoring, "ALERTS_FILE", tmp_path / "reports" / "alerts.json")
    monkeypatch.setattr(monitoring, "load_reference", lambda: reference)
    monkeypatch.setattr(monitoring, "baseline_metrics", lambda: baseline)
    return logs, live


def write_operational_window(logs, window):
    """Two identical URLs carry different decisions and distinct prediction IDs."""
    urls, labels = synthetic_urls(200, seed=7)
    urls[1] = urls[0]
    records = [{"request_id": f"request-{i}", "prediction_id": f"request-{i}:0", "items": 1,
                "url": url, "score": float(score), "flagged": bool(label), "status": "accepted"}
               for i, (url, label, score) in enumerate(zip(urls, labels, scores_for(labels, 8)))]
    records.append({"request_id": "bad-schema", "items": 10, "url": None, "score": None,
                    "flagged": None, "status": "rejected"})
    (logs / f"{window}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in records))
    return records[:-1]


def test_scheduled_run_checks_closed_traffic_once_without_a_demo_marker(operational_stack):
    """Drift and rejected inputs are observed for real request logs without a marker."""
    logs, live = operational_stack
    window = "live-20200101T0000Z"
    write_operational_window(logs, window)
    write_operational_window(logs, "live-20990101T0000Z")

    run = monitoring.run_checks()
    assert window in run["newly_checked"]
    assert any(alert["batch"] == window and "rejected" in alert["check"].lower() for alert in run["alerts"])
    assert monitoring.raise_alerts() == 1
    summary = pd.read_csv(live / "reports" / "monitoring_summary.csv").set_index("batch")
    assert list(summary.index) == [window]
    assert summary.loc[window, "inputs"] == 210
    assert summary.loc[window, "rejected_share"] == pytest.approx(10 / 210)
    assert (live / "reports" / f"{window}.html").is_file()
    assert monitoring.run_checks()["newly_checked"] == []
    assert monitoring.raise_alerts() == 0


def test_delayed_ground_truth_matches_prediction_ids_and_preserves_drift(operational_stack):
    """Partial labels wait; complete labels add one performance report for the same traffic."""
    logs, live = operational_stack
    window = "live-20200101T0005Z"
    accepted = write_operational_window(logs, window)
    monitoring.run_checks()
    report = live / "reports" / f"{window}.html"
    original = report.read_bytes()
    truth = pd.DataFrame({"prediction_id": [row["prediction_id"] for row in accepted],
                          config.TARGET: [int(row["flagged"]) for row in accepted]})
    label_file = live / "labels" / f"{window}.parquet"
    truth.iloc[:-1].to_parquet(label_file)
    assert monitoring.run_checks()["newly_checked"] == []

    performance = f"{window}-performance"
    unexpected = truth.copy()
    unexpected.loc[0, "prediction_id"] = "not-in-this-window"
    unexpected.to_parquet(label_file)
    run = monitoring.run_checks()
    assert run["newly_checked"] == []
    assert [alert["batch"] for alert in run["alerts"]] == [performance]
    assert monitoring.raise_alerts() == 1
    assert not (live / "reports" / f"{performance}.html").exists()

    truth.sample(frac=1, random_state=8).to_parquet(label_file)
    run = monitoring.run_checks()
    assert run["newly_checked"] == [performance]
    summary = pd.read_csv(live / "reports" / "monitoring_summary.csv").set_index("batch")
    assert sorted(summary.index) == [window, performance]
    assert summary.loc[performance, "precision"] == 1.0
    assert summary.loc[performance, "recall"] == 1.0
    assert report.read_bytes() == original
    assert monitoring.run_checks()["newly_checked"] == []
