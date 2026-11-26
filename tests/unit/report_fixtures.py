"""A small synthetic set of report files and pictures, shaped like the files one pipeline run writes.

Used by the tests of the slide builder and of the README updater, so neither needs a real run.
"""

import json
from pathlib import Path

from PIL import Image

METRICS = {"average_precision": 0.9991, "roc_auc": 0.9989, "precision": 0.9914, "recall": 0.9964,
           "false_positive_rate": 0.0056, "f1": 0.9939, "tp": 13148, "fp": 114, "tn": 20153, "fn": 47}
BASELINES = {"url_format_rules": {**METRICS, "precision": 1.0, "recall": 0.9874, "fp": 0, "tp": 13000, "average_precision": 0.9924}}
BATCHES = ["clean_test", "random_values", "swapped_columns", "schema_change", "attacker_adaptation"]
IMAGES = ["figures/eda_format_flags.png", "figures/validation_confusion_matrix.png", "figures/test_confusion_matrix.png",
          "figures/automl_trials.png", "screenshots/airflow_training_graph.png", "screenshots/mlflow_automl_runs.png",
          "screenshots/mlflow_registry.png", "screenshots/mlflow_registry_version.png", "screenshots/api_docs.png",
          "screenshots/evidently_dashboard.png", "screenshots/evidently_drift_random_values.png",
          "screenshots/evidently_tests_attacker.png", "screenshots/airflow_monitoring_runs.png"]


def write(path: Path, value) -> None:
    """Write JSON (any non-string value) or text, creating folders."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value if isinstance(value, str) else json.dumps(value))


def make_reports(root: Path) -> Path:
    """Create root/reports with every file the slide builder and the README updater read."""
    reports = root / "reports"
    summary = {"estimator": "lgbm", "validation": METRICS, "automl_trials": 40, "automl_time_budget_s": 600,
               "automl_search_seconds": 612.0, "format_flag_subgroup": {"average_precision": 0.7}, "baselines": BASELINES}
    write(reports / "automl_summary.json", {
        "1": {**summary, "data_version_name": "raw URL text"},
        "2": {**summary, "data_version_name": "scheme and www removed", "estimator": "xgboost"}})
    write(reports / "training_summary.json", {
        "served": {"registry_version": 2, "semver": "1.1.0", "candidate": "xgboost", "data_version": 2, "threshold": 0.05},
        "registered": {"name": "phishing-url-classifier", "alias": "champion", "versions": [
            {"registry_version": 1, "semver": "1.0.0", "data_version": 1, "estimator": "lgbm", "val_average_precision": 0.998},
            {"registry_version": 2, "semver": "1.1.0", "data_version": 2, "estimator": "xgboost", "val_average_precision": 0.999}]},
        "selection": {"validation": METRICS, "threshold": 0.05, "format_flag_subgroup": {"average_precision": 0.7},
                      "baselines": BASELINES},
        "comparison": [{"data_version": 1, "candidate": "automl_lgbm", "kind": "automl_best_trial", "trials": 40.0,
                        "val_pr_auc": 0.998},
                       {"data_version": 2, "candidate": "automl_xgboost", "kind": "automl_best_trial", "trials": 40.0,
                        "val_pr_auc": 0.93}]})
    cleaning = {"raw_rows": 1000, "duplicate_rows_removed": 5, "over_length_rows_removed": 1, "prepared_rows": 994, "groups": 800,
                "rows_per_split": {"train": 700, "validation": 150, "test": 144}, "groups_in_more_than_one_split": 0,
                "urls_with_conflicting_labels": 0}
    write(reports / "data_preparation.json", {
        "cleaning_v1": cleaning, "cleaning_v2": cleaning,
        "eda_v1": {"phishing_share": 0.43, "median_url_length_by_class": {"0": 27, "1": 34},
                   "share_with_all_three_flags_by_class": {"0": 1.0, "1": 0.0105}}})
    write(reports / "production_validation.json", {
        "validation_baseline": METRICS, "test": METRICS,
        "api_vs_offline": {"rows": 144, "max_abs_score_difference": 1e-12, "same_flag": 144},
        "test_format_flag_subgroup": {"average_precision": 0.69},
        "sent": {name: {"sent": 144, "requests": 1, "request_latency_p50_s": 0.4, "request_latency_p95_s": 0.5} for name in BATCHES},
        "attacker_adaptation": {**METRICS, "recall": 0.45}})
    write(reports / "monitoring" / "alerts.json", [
        {"batch": b, "check": "Value Drift for column url_length", "description": "d"} for b in BATCHES[1:]])
    lines = ["batch,date,rejected_share,inputs,drifted_columns_share,drift_score,precision,recall,alerts"]
    lines += [f"{b},2026-11-20,0.0,144,{0.0 if b == 'clean_test' else 0.9},0.2,,,{0 if b == 'clean_test' else 3}" for b in BATCHES]
    write(reports / "monitoring" / "monitoring_summary.csv", "\n".join(lines) + "\n")
    write(reports / "model_comparison.csv",
          "data_version,candidate,kind,val_pr_auc,val_roc_auc,val_recall_at_p99,val_pr_auc_format_flag_subgroup,trials,selected\n"
          "1,majority_class,baseline,0.4,0.5,0.0,0.01,,False\n1,automl_lgbm,automl_best_trial,0.998,,,,40.0,True\n")
    write(reports / "api_demo.txt", "$ curl -s http://localhost:8000/health\n{\"status\":\"ok\"}\n")
    write(reports / "airflow_runs.json", [{"dag_id": "phishing_training", "run_id": "phishing_training__1", "state": "success"}])
    for relative in IMAGES:
        (reports / relative).parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (1100, 2200 if "dashboard" in relative else 720), (200, 210, 230)).save(reports / relative)
    return reports
