"""The Evidently code of phishing/monitoring.py on 200 synthetic URLs (runs in CI, seconds).

In the real pipeline this code first runs about 45 minutes in, after training and the batch
upload. Here `check_batch` runs against a stand-in reference and a stand-in prediction log, so
a call that does not match the pinned Evidently release fails the fast checks job: a normal
batch, a batch whose inputs were all refused (no URL values at all), and a labelled batch.
"""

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
