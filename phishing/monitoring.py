"""Production monitoring with Evidently.

Reads the API's prediction log, groups it into batches (the X-Batch-Id header sent
with each request), and compares every batch with the validation-set baseline:

  - service health: share of inputs the API rejected (alert above 1%)
  - input drift: drift test on each URL feature, and the share of drifted features
  - output drift: drift test on the model's phishing score
  - performance: precision and recall, for batches whose true labels have arrived
    (alert when either falls more than 5 points below the validation baseline)

Each batch becomes one Evidently snapshot. Snapshots go to a local Evidently
workspace whose dashboard plots these checks over time; failed checks are alerts.
"""

import json
import shutil
import warnings
from datetime import datetime, timedelta

import pandas as pd
from evidently import BinaryClassification, DataDefinition, Dataset, Report
from evidently.metrics import MeanValue, Precision, Recall, RowCount
from evidently.presets import DataDriftPreset
from evidently.sdk.models import PanelMetric
from evidently.sdk.panels import bar_plot_panel, line_plot_panel, text_panel
from evidently.tests import gte, lte
from evidently.ui.workspace import Workspace

from phishing import config
from phishing.features import FORMAT_FLAGS, MONITORED_FEATURES, url_features

DRIFT_COLUMNS = MONITORED_FEATURES + ["score"]


# =============================================================================
# 1. Data: the baseline and the logged production batches
# =============================================================================

def load_reference() -> pd.DataFrame:
    """Validation URLs with the model's scores and true labels (written at training)."""
    reference = pd.read_parquet(config.REFERENCE_FILE)
    reference["rejected"] = 0.0
    return reference


def load_log() -> pd.DataFrame:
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
    definition = DataDefinition(
        numerical_columns=DRIFT_COLUMNS + ["rejected"],
        classification=[BinaryClassification(target=config.TARGET, prediction_labels="flagged",
                                             pos_label=1)] if with_labels else None)
    columns = DRIFT_COLUMNS + ["rejected"] + (["flagged", config.TARGET] if with_labels else [])
    return Dataset.from_pandas(frame[columns], data_definition=definition)


# =============================================================================
# 2. The checks run on every batch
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
    alerts = [{"test": test["name"], "description": test["description"]}
              for test in result["tests"] if "FAIL" in str(test["status"])]
    return values, alerts


# =============================================================================
# 3. Dashboard
# =============================================================================

def create_project():
    """A fresh local Evidently workspace with one project and its dashboard."""
    if config.WORKSPACE_DIR.exists():
        shutil.rmtree(config.WORKSPACE_DIR)
    workspace = Workspace.create(str(config.WORKSPACE_DIR))
    project = workspace.create_project("Phishing URL classifier")
    project.description = "Production batches sent to the deployed API, compared with the validation baseline"
    dashboard = project.dashboard
    dashboard.add_panel(text_panel(title="Phishing URL classifier: production monitoring"))
    dashboard.add_panel(line_plot_panel(
        title="Service: share of inputs rejected by the API (alert above 0.01)",
        values=[PanelMetric(legend="rejected share", metric="MeanValue",
                            metric_labels={"column": "rejected"})], size="half"))
    dashboard.add_panel(bar_plot_panel(
        title="Input drift: share of drifted columns (alert at 0.5)",
        values=[PanelMetric(legend="drifted share", metric="DriftedColumnsCount",
                            metric_labels={"value_type": "share"})], size="half"))
    dashboard.add_panel(line_plot_panel(
        title="Output drift: drift score of the phishing score (drift at 0.1)",
        values=[PanelMetric(legend="score", metric="ValueDrift",
                            metric_labels={"column": "score"})], size="half"))
    dashboard.add_panel(line_plot_panel(
        title="Drift score of the three format flags (drift at 0.1)",
        values=[PanelMetric(legend=column, metric="ValueDrift", metric_labels={"column": column})
                for column in FORMAT_FLAGS], size="half"))
    dashboard.add_panel(line_plot_panel(
        title="Performance on labelled batches: precision and recall",
        values=[PanelMetric(legend="precision", metric="Precision"),
                PanelMetric(legend="recall", metric="Recall")], size="full"))
    project.save()
    return workspace, project


# =============================================================================
# 4. Run the monitoring over every batch in the log
# =============================================================================

def run_monitoring(batches: list[str], baseline: dict) -> pd.DataFrame:
    """Build one snapshot per batch, in order, add them to the dashboard, save an HTML
    report per batch, and write the alerts. Returns the summary table."""
    reference = load_reference()
    log = load_log()
    out_dir = config.REPORTS_DIR / "monitoring"
    out_dir.mkdir(parents=True, exist_ok=True)
    workspace, project = create_project()
    first_day = datetime.fromisoformat(config.FIRST_BATCH_DATE)

    rows, all_alerts = [], []
    for day, batch in enumerate(batches):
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
                                  timestamp=first_day + timedelta(days=day), tags=[batch], name=batch)
        snapshot.save_html(str(out_dir / f"{batch}.html"))
        workspace.add_run(project.id, snapshot, include_data=False)

        values, alerts = snapshot_summary(snapshot)
        for alert in alerts:
            print(f"ALERT [{batch}] {alert['test']}: {alert['description']}")
            all_alerts.append({"batch": batch, **alert})
        rows.append({"batch": batch, "date": (first_day + timedelta(days=day)).date().isoformat(),
                     **values, "alerts": len(alerts)})

    summary = pd.DataFrame(rows)
    summary.to_csv(out_dir / "monitoring_summary.csv", index=False)
    (out_dir / "alerts.json").write_text(json.dumps(all_alerts, indent=2))
    return summary
