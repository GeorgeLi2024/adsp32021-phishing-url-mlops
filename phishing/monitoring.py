"""Production monitoring with Evidently, run by the `phishing_monitoring` Airflow DAG.

The DAG runs every five minutes, and once more right after each production batch.
Each run looks for batches the API has fully received and not yet checked, groups the
API's prediction log by batch (the X-Batch-Id header of each request), and compares
every batch with the validation-set baseline of the champion model:

  - service health: the API answers /health within 5 seconds; share of inputs it
    rejected (alert above 1%)
  - input drift: drift test on each URL feature, and the share of drifted features
  - output drift: drift test on the model's phishing score
  - performance: precision and recall, for batches whose true labels have arrived
    (alert when either falls more than 5 points below the validation baseline)

Each batch becomes one Evidently snapshot with its real timestamp. Snapshots go to the
Evidently workspace served by the `evidently-ui` container, whose dashboard plots these
checks over time. A failed check is an alert: it is printed as an `ALERT` line, appended
to reports/monitoring/alerts.json, and makes the DAG's last task fail, so the run turns
red in Airflow.
"""

import json
import warnings
from datetime import datetime

import pandas as pd
import requests
from evidently import BinaryClassification, DataDefinition, Dataset, Report
from evidently.metrics import MeanValue, Precision, Recall, RowCount
from evidently.presets import DataDriftPreset
from evidently.sdk.models import PanelMetric
from evidently.sdk.panels import bar_plot_panel, line_plot_panel, text_panel
from evidently.tests import gte, lte
from evidently.ui.workspace import Workspace

from phishing import config
from phishing.features import FORMAT_FLAGS, MONITORED_FEATURES, url_features
from phishing.jsonio import read_json, write_json
from phishing.metrics import classification_metrics

DRIFT_COLUMNS = MONITORED_FEATURES + ["score"]
MONITORED_FILE = config.STATE_DIR / "monitored.json"       # batches already checked
LAST_RUN_FILE = config.STATE_DIR / "monitor_last_run.json"  # what the current DAG run looked at
ALERTS_FILE = config.MONITORING_REPORTS_DIR / "alerts.json"
SUMMARY_FILE = config.MONITORING_REPORTS_DIR / "monitoring_summary.csv"


# =============================================================================
# 1. Which batches are there to check
# =============================================================================

def ready_batches() -> list[str]:
    """Batches the validation job has fully sent (and, for labelled batches, labelled),
    oldest first. The marker file is written last, so a batch is never checked half sent."""
    markers = sorted(config.READY_DIR.glob("*.ready"), key=lambda path: path.stat().st_mtime) \
        if config.READY_DIR.exists() else []
    return [marker.stem for marker in markers]


def monitored_batches() -> list[str]:
    """Batches that already have a snapshot."""
    return read_json(MONITORED_FILE, [])


def check_api_health() -> dict:
    """Health check of the deployed API. A slow or failing answer is an alert."""
    try:
        response = requests.get(f"{config.API_URL}/health", timeout=config.API_HEALTH_TIMEOUT_S)
        response.raise_for_status()
    except requests.RequestException as error:
        record_alerts([{"batch": "service", "check": "api_health", "description": f"/health failed: {error}"}])
        raise
    health = response.json()
    print("API health:", health)
    return health


# =============================================================================
# 2. Data: the baseline and the logged production batches
# =============================================================================

def load_reference() -> pd.DataFrame:
    """Validation URLs with the champion's scores and true labels (written at export)."""
    reference = pd.read_parquet(config.REFERENCE_FILE)
    reference["rejected"] = 0.0
    return reference


def baseline_metrics() -> dict:
    """Validation precision and recall at the deployed threshold: what labelled batches
    are compared with."""
    threshold = read_json(config.SERVING_MODEL_DIR / "model_info.json")["threshold"]
    reference = pd.read_parquet(config.REFERENCE_FILE)
    return classification_metrics(reference[config.TARGET], reference["score"], threshold)


def load_log() -> pd.DataFrame:
    """Every input the API has received, one row per log line."""
    with config.PREDICTION_LOG.open() as handle:
        return pd.DataFrame([json.loads(line) for line in handle])


def batch_frame(log: pd.DataFrame, batch: str) -> pd.DataFrame:
    """One row per input the API received in `batch`. Rejected inputs keep their URL
    features (when there is a URL) but have no score."""
    rows = log[log["batch"] == batch]
    # A request refused for its schema is one log line that stands for `items` inputs.
    rows = rows.loc[rows.index.repeat(rows["items"])].reset_index(drop=True)
    features = url_features(rows["url"].fillna(""))
    features.loc[rows["url"].isna(), MONITORED_FEATURES] = float("nan")
    frame = features.astype(float)
    frame["score"] = rows["score"].astype(float)
    frame["flagged"] = rows["flagged"].map({True: 1, False: 0}).astype(float)
    frame["rejected"] = (rows["status"] == "rejected").astype(float)
    frame["url"] = rows["url"]
    labels_file = config.LABELS_DIR / f"{batch}.parquet"
    if labels_file.exists():  # labels that arrived after scoring, matched on the URL sent
        labels = pd.read_parquet(labels_file).drop_duplicates("url")
        frame = frame.merge(labels[["url", config.TARGET]], on="url", how="left")
    return frame


def evidently_dataset(frame: pd.DataFrame, with_labels: bool) -> Dataset:
    """Wrap a frame for Evidently, declaring the numeric columns and (when labels are
    known) the binary classification columns."""
    definition = DataDefinition(
        numerical_columns=DRIFT_COLUMNS + ["rejected"],
        classification=[BinaryClassification(target=config.TARGET, prediction_labels="flagged",
                                             pos_label=1)] if with_labels else None)
    columns = DRIFT_COLUMNS + ["rejected"] + (["flagged", config.TARGET] if with_labels else [])
    return Dataset.from_pandas(frame[columns], data_definition=definition)


# =============================================================================
# 3. The checks run on every batch
# =============================================================================

def monitoring_report(has_inputs: bool, with_labels: bool, baseline: dict) -> Report:
    """Service health always; drift when the batch has input values; precision and
    recall when its labels are known. include_tests=True turns each check into a test
    whose failure is an alert."""
    checks = [MeanValue(column="rejected", tests=[lte(config.REJECTED_SHARE_ALERT)]),
              RowCount(tests=[])]
    if has_inputs:
        # Normed Wasserstein distance for every column (drift at 0.1): unlike p-value
        # tests it does not flag tiny differences just because the batch is large.
        checks.append(DataDriftPreset(columns=DRIFT_COLUMNS, num_method="wasserstein",
                                      drift_share=config.DRIFT_SHARE_ALERT))
    if with_labels:
        checks += [Precision(tests=[gte(baseline["precision"] - config.PERFORMANCE_TOLERANCE)]),
                   Recall(tests=[gte(baseline["recall"] - config.PERFORMANCE_TOLERANCE)])]
    return Report(checks, include_tests=True)


def snapshot_summary(snapshot) -> tuple[dict, list[dict]]:
    """The dashboard numbers and the failed tests (alerts) from one snapshot."""
    result = snapshot.dict()
    values = {}
    for metric in result["metrics"]:
        kind = metric["config"]["type"].removeprefix("evidently:metric_v2:")
        if kind == "MeanValue":
            values["rejected_share"] = metric["value"]
        elif kind == "RowCount":
            values["inputs"] = int(metric["value"])
        elif kind == "DriftedColumnsCount":
            values["drifted_columns_share"] = metric["value"]["share"]
        elif kind == "ValueDrift":
            values[f"drift_{metric['config']['column']}"] = metric["value"]
        elif kind in ("Precision", "Recall"):
            values[kind.lower()] = metric["value"]
    alerts = [{"check": test["name"], "description": test["description"]}
              for test in result["tests"] if "FAIL" in str(test["status"])]
    return values, alerts


# =============================================================================
# 4. Dashboard
# =============================================================================

def open_project():
    """The Evidently workspace and its project, created with its dashboard on first use."""
    config.WORKSPACE_DIR.mkdir(parents=True, exist_ok=True)
    workspace = Workspace.create(str(config.WORKSPACE_DIR))
    existing = workspace.search_project(config.PROJECT_NAME)
    if existing:
        return workspace, existing[0]
    project = workspace.create_project(config.PROJECT_NAME)
    project.description = "Production batches sent to the deployed API, compared with the validation baseline"
    dashboard = project.dashboard
    dashboard.add_panel(text_panel(title="Phishing URL classifier: production monitoring"))
    dashboard.add_panel(line_plot_panel(
        title=f"Service: share of inputs rejected by the API (alert above {config.REJECTED_SHARE_ALERT})",
        values=[PanelMetric(legend="rejected share", metric="MeanValue",
                            metric_labels={"column": "rejected"})], size="half"))
    dashboard.add_panel(bar_plot_panel(
        title=f"Input drift: share of drifted columns (alert at {config.DRIFT_SHARE_ALERT})",
        values=[PanelMetric(legend="drifted share", metric="DriftedColumnsCount",
                            metric_labels={"value_type": "share"})], size="half"))
    dashboard.add_panel(line_plot_panel(
        title=f"Output drift: drift score of the phishing score (drift at {config.DRIFT_THRESHOLD})",
        values=[PanelMetric(legend="score", metric="ValueDrift",
                            metric_labels={"column": "score"})], size="half"))
    dashboard.add_panel(line_plot_panel(
        title=f"Drift score of the three format flags (drift at {config.DRIFT_THRESHOLD})",
        values=[PanelMetric(legend=column, metric="ValueDrift", metric_labels={"column": column})
                for column in FORMAT_FLAGS], size="half"))
    dashboard.add_panel(line_plot_panel(
        title="Performance on labelled batches: precision and recall",
        values=[PanelMetric(legend="precision", metric="Precision"),
                PanelMetric(legend="recall", metric="Recall")], size="full"))
    project.save()
    return workspace, project


def reset_dashboard() -> None:
    """Delete the dashboard project, with all its snapshots, so a new validation run starts
    with an empty dashboard. The workspace folder itself stays: the dashboard container
    has it mounted."""
    if not config.WORKSPACE_DIR.exists():
        return
    workspace = Workspace.create(str(config.WORKSPACE_DIR))
    for project in workspace.search_project(config.PROJECT_NAME):
        workspace.delete_project(project.id)


# =============================================================================
# 5. One monitoring run
# =============================================================================

def record_alerts(alerts: list[dict]) -> None:
    """Append alerts to reports/monitoring/alerts.json, replacing earlier alerts of the
    same batch and test (a rerun of a check does not duplicate them)."""
    stamped = [{**alert, "time": datetime.now().isoformat(timespec="seconds")} for alert in alerts]
    replaced = {(alert["batch"], alert["check"]) for alert in stamped}
    kept = [a for a in read_json(ALERTS_FILE, []) if (a["batch"], a["check"]) not in replaced]
    write_json(ALERTS_FILE, kept + stamped)


def update_summary(row: dict) -> None:
    """Add or replace the batch's row in reports/monitoring/monitoring_summary.csv."""
    frame = pd.read_csv(SUMMARY_FILE) if SUMMARY_FILE.exists() else pd.DataFrame()
    if "batch" in frame:
        frame = frame[frame["batch"] != row["batch"]]
    frame = pd.concat([frame, pd.DataFrame([row])], ignore_index=True)
    SUMMARY_FILE.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(SUMMARY_FILE, index=False)


def check_batch(batch: str, log: pd.DataFrame, reference: pd.DataFrame, baseline: dict,
                workspace, project) -> list[dict]:
    """Snapshot one batch against the baseline, add it to the dashboard, save its HTML
    report and summary row, and return its alerts."""
    current = batch_frame(log, batch)
    with_labels = config.TARGET in current and current[config.TARGET].notna().all()
    has_inputs = current["url_length"].notna().any()
    report = monitoring_report(has_inputs, with_labels, baseline)
    reference_data = reference if with_labels else reference.drop(columns=[config.TARGET])
    with warnings.catch_warnings():
        # A batch whose requests were all refused has no URL values; numpy warns
        # about the empty columns, which the rejected-share check already reports.
        warnings.simplefilter("ignore", RuntimeWarning)
        snapshot = report.run(evidently_dataset(current, with_labels),
                              evidently_dataset(reference_data, with_labels),
                              timestamp=datetime.now(), tags=[batch], name=batch)
    config.MONITORING_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    snapshot.save_html(str(config.MONITORING_REPORTS_DIR / f"{batch}.html"))
    workspace.add_run(project.id, snapshot, include_data=False)

    values, alerts = snapshot_summary(snapshot)
    alerts = [{"batch": batch, **alert} for alert in alerts]
    for alert in alerts:
        print(f"ALERT [{batch}] {alert['check']}: {alert['description']}")
    update_summary({"batch": batch, "date": datetime.now().isoformat(timespec="seconds"),
                    **values, "alerts": len(alerts)})
    return alerts


def run_checks(batch: str | None = None) -> dict:
    """Check the named batch, or every ready batch not yet checked. Writes the alerts of
    the batches this run is about to LAST_RUN_FILE, which the final DAG task reads.

    A named batch that an earlier scheduled run already checked is not checked twice,
    but its recorded alerts still belong to this run, so a triggered run for a corrupted
    batch turns red whichever run happened to check it first.
    """
    done = monitored_batches()
    ready = ready_batches()
    if batch:
        if batch not in ready:
            raise ValueError(f"Batch {batch} is not ready (ready: {ready})")
        todo, concerned = ([] if batch in done else [batch]), [batch]
    else:
        todo = [name for name in ready if name not in done]
        concerned = todo

    if todo:
        reference, baseline, log = load_reference(), baseline_metrics(), load_log()
        workspace, project = open_project()
        for name in todo:
            alerts = check_batch(name, log, reference, baseline, workspace, project)
            if alerts:
                record_alerts(alerts)
            write_json(MONITORED_FILE, monitored_batches() + [name])
    else:
        print("No new batches to check." if not batch else f"Batch {batch} was already checked.")

    alerts = [a for a in read_json(ALERTS_FILE, []) if a["batch"] in concerned]
    result = {"batches": concerned, "newly_checked": todo, "alerts": alerts}
    write_json(LAST_RUN_FILE, result)
    return result


def raise_alerts() -> int:
    """Fail (exit status 1) when the run found alerts: the red Airflow run is the alert."""
    result = read_json(LAST_RUN_FILE, {"batches": [], "alerts": []})
    for alert in result["alerts"]:
        print(f"ALERT [{alert['batch']}] {alert['check']}: {alert['description']}")
    if result["alerts"]:
        print(f"{len(result['alerts'])} alert(s) for batch(es) {result['batches']}")
        return 1
    print(f"No alerts for batches {result['batches'] or 'none (nothing new)'}")
    return 0
