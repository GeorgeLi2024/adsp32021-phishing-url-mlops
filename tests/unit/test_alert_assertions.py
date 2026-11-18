"""The anomaly verification (tools/check_alerts.py): the pattern it must accept and refuse."""

import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("check_alerts", Path(__file__).resolve().parents[2] / "tools" / "check_alerts.py")
check_alerts = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check_alerts)


def alert(batch, check):
    """One alert record as the monitoring writes it."""
    return {"batch": batch, "check": check, "description": "x"}


GOOD_COUNTS = {"clean_test": 0, "random_values": 12, "swapped_columns": 11, "schema_change": 1, "attacker_adaptation": 11}
GOOD_ALERTS = [alert("random_values", "Value Drift for column url_length"), alert("swapped_columns", "Share of Drifted Columns"),
               alert("schema_change", "Mean value of 'rejected': Less or Equal 0.010"),
               alert("attacker_adaptation", "Recall metric: Greater or Equal 0.946")]


def test_the_designed_pattern_passes():
    """Clean batch quiet, every corruption caught, the two special cases by the right check."""
    assert all(row["ok"] for row in check_alerts.evaluate(GOOD_COUNTS, GOOD_ALERTS))


def test_attacker_batch_passes_on_drift_alone_and_reports_the_recall_it_measured():
    """Drift always shows on the attacker batch; the recall alert needs a real drop, so it is measured, not required."""
    alerts = [a for a in GOOD_ALERTS if a["batch"] != "attacker_adaptation"] + [alert("attacker_adaptation", "Value Drift")]
    recalls = {"clean_test": 0.95, "attacker_adaptation": 0.93}
    rows = {r["batch"]: r for r in check_alerts.evaluate(GOOD_COUNTS, alerts, recalls)}
    assert rows["attacker_adaptation"]["ok"] is True
    assert "0.930" in rows["attacker_adaptation"]["note"] and "0.950" in rows["attacker_adaptation"]["note"]


def test_an_alert_on_the_clean_batch_fails():
    """A false alarm on clean data fails the run."""
    counts = {**GOOD_COUNTS, "clean_test": 1}
    rows = {r["batch"]: r["ok"] for r in check_alerts.evaluate(counts, GOOD_ALERTS + [alert("clean_test", "Value Drift")])}
    assert rows["clean_test"] is False


def test_a_missed_corruption_fails():
    """A corrupted batch with no alert fails the run."""
    counts = {**GOOD_COUNTS, "swapped_columns": 0}
    rows = {r["batch"]: r["ok"] for r in check_alerts.evaluate(counts, GOOD_ALERTS)}
    assert rows["swapped_columns"] is False


def test_schema_change_must_be_caught_by_the_rejected_share_check():
    """Caught, but by the wrong check, still fails: only the rejected share can see a refused schema."""
    alerts = [a for a in GOOD_ALERTS if a["batch"] != "schema_change"] + [alert("schema_change", "Value Drift")]
    rows = {r["batch"]: r["ok"] for r in check_alerts.evaluate(GOOD_COUNTS, alerts)}
    assert rows["schema_change"] is False


def test_a_batch_that_was_never_monitored_fails():
    """No row for a batch means the monitoring never ran on it."""
    counts = {k: v for k, v in GOOD_COUNTS.items() if k != "attacker_adaptation"}
    rows = {r["batch"]: r["ok"] for r in check_alerts.evaluate(counts, GOOD_ALERTS)}
    assert rows["attacker_adaptation"] is False
