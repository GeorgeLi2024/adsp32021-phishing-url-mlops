"""Production monitoring with Evidently, run by the `phishing_monitoring` Airflow DAG.

The DAG runs every five minutes, and once more right after each production batch.
Scheduled runs also check closed five-minute windows of all requests the API logged,
without a caller batch ID or a validation marker. The validation DAG uses a separate
named batch flow. Both compare the logged inputs with the champion's validation baseline:

  - service health: the API answers /health within 5 seconds; share of inputs it
    rejected (alert above 1%)
  - input drift: drift test on each URL feature, and the share of drifted features
  - output drift: drift test on the model's phishing score
  - performance: precision and recall, for batches whose true labels have arrived
    (alert when either falls more than 5 points below the validation baseline)

Each batch becomes one Evidently snapshot with its real timestamp. Snapshots go to the
Evidently workspace served by the `evidently-ui` container, whose dashboard plots these
checks over time. A failed check is an alert: it is printed as an `ALERT` line, appended
to the corresponding alerts.json, and makes the DAG's last task fail, so the run turns
red in Airflow. Late operational labels add a separate performance snapshot.
"""

import json
import warnings
from datetime import datetime
from pathlib import Path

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
from phishing.traffic import closed_window_logs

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


def load_log(path: Path | None = None) -> pd.DataFrame:
    """Read one log row per line, preserving JSON booleans and raw URL strings."""
    path = config.PREDICTION_LOG if path is None else path
    with path.open() as handle:
        return pd.DataFrame([json.loads(line) for line in handle])


def batch_frame(log: pd.DataFrame, batch: str) -> pd.DataFrame:
    """One row per input the API received in `batch`. Rejected inputs keep their URL
    features (when there is a URL) but have no score."""
    frame = prediction_frame(log[log["batch"] == batch])
    labels_file = config.LABELS_DIR / f"{batch}.parquet"
    if labels_file.exists():  # the demo's fixed labelled test rows come from Delta
        labels = pd.read_parquet(labels_file).drop_duplicates("url")
        frame = frame.merge(labels[["url", config.TARGET]], on="url", how="left")
    return frame


def prediction_frame(rows: pd.DataFrame) -> pd.DataFrame:
    """Build monitoring features from scored and refused inputs in the raw log."""
    # A request refused for its schema is one log line that stands for `items` inputs.
    rows = rows.loc[rows.index.repeat(rows["items"])].reset_index(drop=True)
    features = url_features(rows["url"].fillna(""))
    features.loc[rows["url"].isna(), MONITORED_FEATURES] = float("nan")
    frame = features.astype(float)
    frame["score"] = rows["score"].astype(float)
    frame["flagged"] = rows["flagged"].map({True: 1, False: 0}).astype(float)
    frame["rejected"] = (rows["status"] == "rejected").astype(float)
    frame["url"] = rows["url"]
    if "prediction_id" in rows:
        frame["prediction_id"] = rows["prediction_id"]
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
        checks += performance_checks(baseline)
    return Report(checks, include_tests=True)


def performance_checks(baseline: dict) -> list:
    """Check precision and recall against the same tolerances used for validation."""
    return [Precision(tests=[gte(baseline["precision"] - config.PERFORMANCE_TOLERANCE)]),
            Recall(tests=[gte(baseline["recall"] - config.PERFORMANCE_TOLERANCE)])]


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

def open_project(project_name: str = config.PROJECT_NAME):
    """The Evidently workspace and its project, created with its dashboard on first use."""
    config.WORKSPACE_DIR.mkdir(parents=True, exist_ok=True)
    workspace = Workspace.create(str(config.WORKSPACE_DIR))
    existing = workspace.search_project(project_name)
    if existing:
        return workspace, existing[0]
    project = workspace.create_project(project_name)
    project.description = "API request logs compared with the validation baseline"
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

def record_alerts(alerts: list[dict], path: Path | None = None) -> None:
    """Append alerts to the report's alert log, replacing earlier alerts of the
    same batch and test (a rerun of a check does not duplicate them)."""
    path = ALERTS_FILE if path is None else path
    stamped = [{**alert, "time": datetime.now().isoformat(timespec="seconds")} for alert in alerts]
    replaced = {(alert["batch"], alert["check"]) for alert in stamped}
    kept = [a for a in read_json(path, []) if (a["batch"], a["check"]) not in replaced]
    write_json(path, kept + stamped)


def update_summary(row: dict, path: Path | None = None) -> None:
    """Add or replace a single batch or window row in its summary."""
    path = SUMMARY_FILE if path is None else path
    frame = pd.read_csv(path) if path.exists() else pd.DataFrame()
    if "batch" in frame:
        frame = frame[frame["batch"] != row["batch"]]
    frame = pd.concat([frame, pd.DataFrame([row])], ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".csv.tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def check_batch(batch: str, log: pd.DataFrame, reference: pd.DataFrame, baseline: dict,
                workspace, project) -> list[dict]:
    """Snapshot one batch against the baseline, add it to the dashboard, save its HTML
    report and summary row, and return its alerts."""
    current = batch_frame(log, batch)
    return check_frame(batch, current, reference, baseline, workspace, project)


def check_frame(batch: str, current: pd.DataFrame, reference: pd.DataFrame, baseline: dict,
                workspace, project, *, performance_only: bool = False, operational: bool = False) -> list[dict]:
    """Publish a validation or operational snapshot, summary and its failing checks."""
    with_labels = config.TARGET in current and current[config.TARGET].notna().all()
    report = (Report(performance_checks(baseline), include_tests=True) if performance_only
              else monitoring_report(current["url_length"].notna().any(), with_labels, baseline))
    reference_data = reference if with_labels else reference.drop(columns=[config.TARGET])
    with warnings.catch_warnings():
        # A batch whose requests were all refused has no URL values; numpy warns
        # about the empty columns, which the rejected-share check already reports.
        warnings.simplefilter("ignore", RuntimeWarning)
        snapshot = report.run(evidently_dataset(current, with_labels),
                              evidently_dataset(reference_data, with_labels),
                              timestamp=datetime.now(), tags=[batch], name=batch)
    report_dir = config.OPERATIONAL_STATE_DIR / "reports" if operational else config.MONITORING_REPORTS_DIR
    report_dir.mkdir(parents=True, exist_ok=True)
    html = report_dir / f"{batch}.html"
    # The local workspace generates its own IDs. On an incomplete prior save, check
    # its persisted run name before adding another snapshot for the same closed window.
    already_published = operational and html.exists() and any(
        (run := workspace.get_run(project.id, run_id)) is not None and run.name == batch
        for run_id in workspace.list_runs(project.id))
    if not already_published:
        snapshot.save_html(str(html))
        workspace.add_run(project.id, snapshot, include_data=False)

    values, alerts = snapshot_summary(snapshot)
    alerts = [{"batch": batch, **alert} for alert in alerts]
    for alert in alerts:
        print(f"ALERT [{batch}] {alert['check']}: {alert['description']}")
    update_summary({"batch": batch, "date": datetime.now().isoformat(timespec="seconds"),
                    **values, "alerts": len(alerts)},
                   report_dir / "monitoring_summary.csv" if operational else None)
    return alerts


def labelled_operational_frame(frame: pd.DataFrame, path: Path) -> pd.DataFrame | None:
    """Return scored rows with complete trusted labels for these exact predictions."""
    labels = pd.read_parquet(path, columns=["prediction_id", config.TARGET])
    scored = frame.loc[frame["rejected"] == 0]
    if scored.empty and labels.empty:
        return None
    if ("prediction_id" not in scored or scored["prediction_id"].isna().any()
            or scored["prediction_id"].duplicated().any() or scored["flagged"].isna().any()):
        raise ValueError(f"Scored predictions need unique IDs and decisions for {path.stem}")
    if (labels["prediction_id"].duplicated().any() or not labels[config.TARGET].isin([0, 1]).all()
            or not labels["prediction_id"].isin(scored["prediction_id"]).all()):
        raise ValueError(f"Invalid operational labels for {path.stem}")
    if len(labels) != len(scored) or scored.empty:
        return None
    return scored.merge(labels, on="prediction_id", validate="one_to_one")


def run_operational_checks() -> tuple[list[str], list[dict]]:
    """Check closed request windows and separately check newly complete ground truth."""
    state_dir = config.OPERATIONAL_STATE_DIR
    state_path = state_dir / "completed.json"
    completed = read_json(state_path, {})
    label_dir = state_dir / "labels"
    work = []
    for path in closed_window_logs(config.OPERATIONAL_LOG_DIR):
        label_path = label_dir / f"{path.stem}.parquet"
        needs_drift = path.stem not in completed
        needs_performance = label_path.exists() and f"{path.stem}-performance" not in completed
        if needs_drift or needs_performance:
            work.append((path, label_path, needs_drift, needs_performance))
    if not work:
        return [], []

    reference, baseline = load_reference(), baseline_metrics()
    workspace, project = open_project(f"{config.PROJECT_NAME} live traffic")
    checked, alerts = [], []
    alert_path = state_dir / "reports" / "alerts.json"
    for path, label_path, needs_drift, needs_performance in work:
        frame = prediction_frame(load_log(path))
        phases = [(path.stem, frame, False)] if needs_drift else []
        if needs_performance:
            performance_name = f"{path.stem}-performance"
            try:
                labelled = labelled_operational_frame(frame, label_path)
            except (OSError, ValueError, KeyError) as error:
                alert = {"batch": performance_name, "check": "ground_truth_integrity",
                         "description": str(error)}
                record_alerts([alert], alert_path)
                alerts.append(alert)
            else:
                if labelled is not None:
                    phases.append((performance_name, labelled, True))
        for name, inputs, performance_only in phases:
            found = check_frame(name, inputs, reference, baseline, workspace, project,
                                performance_only=performance_only, operational=True)
            if found:
                record_alerts(found, alert_path)
            completed[name] = datetime.now().isoformat(timespec="seconds")
            write_json(state_path, completed)
            checked.append(name)
            alerts.extend(found)
    return checked, alerts


def run_checks(batch: str | None = None) -> dict:
    """Check the named demo batch, or closed traffic windows and ready demo batches.
    LAST_RUN_FILE holds the alerts for the batches and windows this run checked.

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
        print("No new demo batches to check." if not batch else f"Batch {batch} was already checked.")

    alerts = [a for a in read_json(ALERTS_FILE, []) if a["batch"] in concerned]
    live, live_alerts = run_operational_checks() if batch is None else ([], [])
    observed = list(dict.fromkeys(concerned + live + [alert["batch"] for alert in live_alerts]))
    result = {"batches": observed, "newly_checked": todo + live, "alerts": alerts + live_alerts}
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
