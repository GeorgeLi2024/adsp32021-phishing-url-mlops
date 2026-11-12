#!/usr/bin/env python3
"""List what the MLflow tracking server holds, as plain files in reports/.

    python tools/export_mlflow.py        (runs inside the stack: see scripts/run_all.sh)

Writes
  reports/mlflow_runs.csv       one row per run of the experiment: name, kind, estimator,
                                every parameter (hyperparameters) and metric
  reports/mlflow_registry.json  the registered model: versions, semantic version tags, aliases
  reports/mlflow_artifacts.txt  the artifact files of each `automl-best` run and of each logged model
                                (MLflow 3 stores a logged model outside the run's artifact folder)

This is the text evidence for experiment tracking (hyperparameters, metrics, artifacts
and registered versions) beside the screenshots of the MLflow pages. The full database
and artifact files are exported separately by scripts/run_all.sh.
"""

import sys
from pathlib import Path

import mlflow
from mlflow import MlflowClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from phishing import config  # noqa: E402
from phishing.jsonio import write_json  # noqa: E402


def list_artifacts(client: MlflowClient, run_id: str, path: str = "") -> list[str]:
    """All artifact file paths of a run, folders expanded."""
    files = []
    for item in client.list_artifacts(run_id, path or None):
        files += list_artifacts(client, run_id, item.path) if item.is_dir else [item.path]
    return files


def list_model_artifacts(client: MlflowClient, model_id: str, path: str = "") -> list[str]:
    """All artifact file paths of a logged model, folders expanded."""
    files = []
    for item in client.list_logged_model_artifacts(model_id, path or None):
        files += list_model_artifacts(client, model_id, item.path) if item.is_dir else [item.path]
    return files


def main() -> None:
    """Write the three listing files."""
    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    client = MlflowClient()
    runs = mlflow.search_runs(experiment_names=[config.EXPERIMENT_NAME], output_format="pandas")
    runs = runs.rename(columns={"tags.mlflow.runName": "run_name", "tags.mlflow.parentRunId": "parent_run_id"})
    front = [c for c in ("run_id", "run_name", "parent_run_id", "tags.kind", "tags.estimator", "status") if c in runs]
    runs = runs[front + [c for c in runs.columns if c not in front]]
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    runs.to_csv(config.REPORTS_DIR / "mlflow_runs.csv", index=False)

    name = config.REGISTERED_MODEL_NAME
    registered = client.get_registered_model(name)
    versions = [{"registry_version": int(v.version), "tags": dict(v.tags), "description": v.description,
                 "aliases": [a for a, version in registered.aliases.items() if version == v.version],
                 "run_id": v.run_id, "source": v.source}
                for v in client.search_model_versions(f"name='{name}'")]
    write_json(config.REPORTS_DIR / "mlflow_registry.json", {"name": name, "aliases": dict(registered.aliases),
                                                            "versions": versions})

    lines = []
    for run_id in runs.loc[runs["run_name"] == "automl-best", "run_id"]:
        lines.append(f"run {run_id} (automl-best)")
        lines += [f"  {path}" for path in list_artifacts(client, run_id)]
    experiment = client.get_experiment_by_name(config.EXPERIMENT_NAME)
    model_files = 0
    for logged in client.search_logged_models(experiment_ids=[experiment.experiment_id], max_results=100):
        lines.append(f"logged model {logged.model_id} ({logged.name}, run {logged.source_run_id})")
        files = list_model_artifacts(client, logged.model_id)
        model_files += len(files)
        lines += [f"  {path}" for path in files]
    if not model_files:
        raise SystemExit("No logged model with artifact files was found: the registered model is missing from the export")
    (config.REPORTS_DIR / "mlflow_artifacts.txt").write_text("\n".join(lines) + "\n")
    print(f"{len(runs)} runs, {len(versions)} registered versions, aliases {dict(registered.aliases)}")


if __name__ == "__main__":
    main()
