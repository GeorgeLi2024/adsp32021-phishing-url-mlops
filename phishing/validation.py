"""Production validation and drift simulation against the deployed API.

Run by the `phishing_production_validation` Airflow DAG, one step per task:

1. Baseline validation. The held-out test URLs, which no fit, tuning, model selection or
   threshold has used, are sent to the API as batch `clean_test`. Then the test labels are released, the API's scores are
   compared with the registered model run offline, and test performance is compared
   with the validation baseline. The monitoring must raise no alert on this batch.
2. Drift simulation. Four corrupted copies of the clean batch (phishing/corruptions.py)
   are built, each from version 0 of the Delta table `production_batches` (the clean
   batch) and saved as the next version, so every batch can be reloaded later. Each is
   sent to the API; the monitoring DAG is triggered after each one and must raise at
   least one alert.

This is the ONLY module that selects the test split (tools/check_isolation.py enforces
it). Cleaning and the split assignment (data.prepare) touch every row once, because each
row needs a split; `clean_batch_from_test_split` below is the first place the test rows
and their labels are picked out and used.
"""

import shutil
import time
from datetime import datetime, timezone

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import requests

from phishing import config, corruptions, data, figures
from phishing.jsonio import read_json, update_json
from phishing.metrics import all_format_flags, classification_metrics

PRODUCTION_REPORT = config.REPORTS_DIR / "production_validation.json"
SENT_FILE = config.STATE_DIR / "sent.json"


# =============================================================================
# 1. Starting a run and building the batches
# =============================================================================

def batch_version(name: str) -> int:
    """Version of `production_batches` that holds the batch: 0 clean, then 1 to 4."""
    return 0 if name == config.CLEAN_BATCH else config.SCENARIOS.index(name) + 1


def reset_state() -> None:
    """Start a validation run from an empty slate: empty prediction log, no ready
    markers, no released labels, no earlier snapshots or reports. Files are removed one
    by one and folders emptied rather than deleted, because the API and dashboard
    containers have these folders mounted."""
    config.PREDICTION_LOG.unlink(missing_ok=True)
    for folder in (config.READY_DIR, config.LABELS_DIR, config.MONITORING_REPORTS_DIR):
        shutil.rmtree(folder, ignore_errors=True)
    for name in ("monitored.json", "monitor_last_run.json", "sent.json"):
        (config.STATE_DIR / name).unlink(missing_ok=True)
    for path in config.STATE_DIR.glob("scores_*.parquet"):
        path.unlink()
    PRODUCTION_REPORT.unlink(missing_ok=True)
    from phishing import monitoring   # imported here: it needs the Evidently package
    monitoring.reset_dashboard()
    config.READY_DIR.mkdir(parents=True, exist_ok=True)
    print("Validation state reset")


def clean_batch_from_test_split() -> pd.DataFrame:
    """The held-out test rows of the champion's data version: the clean production batch.
    The first place the test rows and their labels are picked out and used."""
    version = read_json(config.SERVING_MODEL_DIR / "model_info.json")["data_version"]
    frame = data.load_version(config.URLS_TABLE, version)
    test = frame[frame["split"] == config.TEST_SPLIT]
    return test[["row_id", "url", config.TARGET]].reset_index(drop=True)


def prepare_clean_batch() -> int:
    """Save the clean test batch as version 0 of `production_batches`."""
    clean = clean_batch_from_test_split()
    data.ensure_version(config.BATCHES_TABLE, 0, clean, "clean test batch (held-out test split)")
    print(f"Clean batch: {len(clean):,} test URLs saved as production_batches version 0")
    return len(clean)


def make_batch(name: str) -> int:
    """Roll back to the clean batch (version 0), corrupt it, and save the result as the
    next version of `production_batches`."""
    clean = data.load_version(config.BATCHES_TABLE, 0)
    corrupted = corruptions.SCENARIO_FUNCTIONS[name](clean)
    version = batch_version(name)
    data.ensure_version(config.BATCHES_TABLE, version, corrupted, f"{name}: made from version 0")
    print(f"{name}: {len(corrupted):,} rows saved as production_batches version {version}")
    return version


# =============================================================================
# 2. Sending a batch to the API
# =============================================================================

def mark_ready(name: str) -> None:
    """Tell the monitoring that the batch is complete (written last, after all requests
    and, for labelled batches, after the labels)."""
    config.READY_DIR.mkdir(parents=True, exist_ok=True)
    (config.READY_DIR / f"{name}.ready").write_text(datetime.now(timezone.utc).isoformat())


def send_batch(name: str) -> dict:
    """Send the batch in chunks of `API_BATCH_SIZE`; save one row per input with the
    API's answer, and the request latencies. Unlabelled batches are marked ready here."""
    batch = data.load_version(config.BATCHES_TABLE, batch_version(name))
    field, values = corruptions.request_body(batch)
    answers, latencies = [], []
    for start in range(0, len(values), config.API_BATCH_SIZE):
        chunk = values[start:start + config.API_BATCH_SIZE]
        began = time.perf_counter()
        response = requests.post(f"{config.API_URL}/predict", json={field: chunk},
                                 headers={"X-Batch-Id": name}, timeout=120)
        latencies.append(time.perf_counter() - began)
        if response.status_code == 200:
            answers += response.json()["predictions"]
        else:  # the whole request was refused
            answers += [{"url": value, "phishing_probability": None, "is_phishing": None,
                         "error": f"HTTP {response.status_code}"} for value in chunk]
    result = pd.DataFrame(answers)
    config.STATE_DIR.mkdir(parents=True, exist_ok=True)
    result.to_parquet(config.STATE_DIR / f"scores_{name}.parquet", index=False)
    sent = {"sent": len(values), "scored": int(result["phishing_probability"].notna().sum()),
            "rejected": int(result["error"].notna().sum()), "requests": len(latencies),
            "request_latency_p50_s": float(np.percentile(latencies, 50)),
            "request_latency_p95_s": float(np.percentile(latencies, 95))}
    update_json(SENT_FILE, name, sent)
    print(f"{name:20s} sent {sent['sent']:6d}, scored {sent['scored']:6d}, rejected {sent['rejected']:6d}, "
          f"p50 {sent['request_latency_p50_s']:.2f}s p95 {sent['request_latency_p95_s']:.2f}s per request")
    if name not in config.LABELLED_BATCHES:
        mark_ready(name)
    return sent


def release_labels(name: str) -> None:
    """True labels arrive after scoring; the monitoring joins them on the URL sent. For
    the clean batch this is the first time the test labels are used."""
    batch = data.load_version(config.BATCHES_TABLE, batch_version(name))
    config.LABELS_DIR.mkdir(parents=True, exist_ok=True)
    batch[["url", config.TARGET]].to_parquet(config.LABELS_DIR / f"{name}.parquet", index=False)
    mark_ready(name)
    print(f"Labels of {name} released ({len(batch):,} rows)")


# =============================================================================
# 3. Baseline validation
# =============================================================================

def compare_with_baseline() -> dict:
    """The API against the registered model run offline, and test against validation."""
    info = read_json(config.SERVING_MODEL_DIR / "model_info.json")
    threshold = info["threshold"]
    health = requests.get(f"{config.API_URL}/health", timeout=10).json()
    clean = data.load_version(config.BATCHES_TABLE, 0)
    answers = pd.read_parquet(config.STATE_DIR / f"scores_{config.CLEAN_BATCH}.parquet")
    api = answers["phishing_probability"].to_numpy(dtype=float)
    api_flags = answers["is_phishing"].to_numpy(dtype=bool)  # the API's own decision

    # 1. The API returns what the registered model returns offline.
    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    offline_model = mlflow.sklearn.load_model(f"models:/{config.REGISTERED_MODEL_NAME}@{config.CHAMPION_ALIAS}")
    offline = offline_model.predict_proba(clean["url"].tolist())[:, 1]
    agreement = {"rows": len(clean), "max_abs_score_difference": float(np.max(np.abs(api - offline))),
                 "same_flag": int((api_flags == (offline >= threshold)).sum())}

    # 2. Test performance (labels used for the first time) against the validation baseline.
    reference = pd.read_parquet(config.REFERENCE_FILE)
    baseline = classification_metrics(reference[config.TARGET], reference["score"], threshold)
    test = classification_metrics(clean[config.TARGET], api, threshold)
    flags = all_format_flags(clean["url"])
    test_subgroup = classification_metrics(clean[config.TARGET].to_numpy()[flags], api[flags], threshold)
    figures.confusion_figure(test, config.REPORTS_DIR / "figures" / "test_confusion_matrix.png",
                             f"Test set through the API, threshold {threshold:.3f}")

    report = {"api_health": health, "api_vs_offline": agreement, "validation_baseline": baseline,
              "test": test, "test_format_flag_subgroup": test_subgroup,
              "batch_versions": {name: batch_version(name) for name in [config.CLEAN_BATCH, *config.SCENARIOS]}}
    for key, value in report.items():
        update_json(PRODUCTION_REPORT, key, value)
    print(f"API vs offline: largest score difference {agreement['max_abs_score_difference']:.2e}, "
          f"same flag on {agreement['same_flag']:,} of {agreement['rows']:,}")
    print(f"Validation PR-AUC {baseline['average_precision']:.4f} precision {baseline['precision']:.4f} "
          f"recall {baseline['recall']:.4f} | test PR-AUC {test['average_precision']:.4f} "
          f"precision {test['precision']:.4f} recall {test['recall']:.4f}")
    return report


# =============================================================================
# 4. Summary after the drift simulation
# =============================================================================

def summarize() -> dict:
    """Add the drift simulation results to reports/production_validation.json: what was
    sent, the performance on the labelled attacker batch, and the monitoring outcome of
    every batch."""
    threshold = read_json(config.SERVING_MODEL_DIR / "model_info.json")["threshold"]
    attacker_version = batch_version("attacker_adaptation")
    attacker_batch = data.load_version(config.BATCHES_TABLE, attacker_version)
    attacker_scores = pd.read_parquet(config.STATE_DIR / "scores_attacker_adaptation.parquet")[
        "phishing_probability"].to_numpy(dtype=float)
    attacker = classification_metrics(attacker_batch[config.TARGET], attacker_scores, threshold)

    summary_csv = config.MONITORING_REPORTS_DIR / "monitoring_summary.csv"
    monitoring_summary = pd.read_csv(summary_csv).astype(object).where(lambda f: f.notna(), None)
    report = {"batch_table_history": data.table_history(config.BATCHES_TABLE),
              "sent": read_json(SENT_FILE, {}), "attacker_adaptation": attacker,
              "monitoring_summary": monitoring_summary.to_dict("records")}
    for key, value in report.items():
        update_json(PRODUCTION_REPORT, key, value)
    print(f"attacker_adaptation: precision {attacker['precision']:.4f} recall {attacker['recall']:.4f}")
    return report
