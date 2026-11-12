"""Model Registry: semantic versions, the champion alias, and the serving export.

MLflow numbers registered versions 1, 2, 3, ... . Each version also gets a semantic
version tag (MAJOR.MINOR.PATCH, rule in semver.py) and the version to deploy carries
the alias "champion". The serving image is built from whatever "champion" points to
and is tagged with that semantic version.

Semantic versioning rule:
  MAJOR  the API input schema changes (a new or renamed request field)
  MINOR  a retrained or different model behind the same schema
  PATCH  only the decision threshold changes
The first run registers the data version 1 winner as 1.0.0 and the data version 2
winner as 1.1.0 (a different model behind the same schema).
"""

import hashlib
import shutil

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
import sklearn
from mlflow import MlflowClient

from phishing import config, figures, train
from phishing.jsonio import read_json, write_json
from phishing.semver import next_semver


# =============================================================================
# 1. Semantic versions
# =============================================================================

def registry_semvers(client: MlflowClient) -> list[str]:
    """The semantic versions already tagged on versions of the registered model."""
    versions = client.search_model_versions(f"name='{config.REGISTERED_MODEL_NAME}'")
    return [version.tags["semver"] for version in versions if "semver" in version.tags]


# =============================================================================
# 2. Tag the registered versions and pick the champion
# =============================================================================

def promote() -> dict:
    """Give every version registered by the AutoML steps its semantic version and tags,
    then point the champion alias at the winner of `train.pick_champion`."""
    client = MlflowClient(config.MLFLOW_TRACKING_URI)
    summaries = [read_json(config.STATE_DIR / f"automl_v{version}.json") for version in config.DATA_VERSIONS]
    champion = train.pick_champion(summaries)

    registered = []
    for summary in summaries:
        name, version = config.REGISTERED_MODEL_NAME, str(summary["registered_version"])
        semver = next_semver(registry_semvers(client))
        tags = {
            "semver": semver,
            "data_version": str(summary["data_version"]),
            "data_version_name": summary["data_version_name"],
            "feature_version": summary["feature_version"],
            "estimator": summary["estimator"],
            "threshold": f"{summary['threshold']:.6f}",
            "val_average_precision": f"{summary['validation']['average_precision']:.4f}",
            "val_recall_at_99_precision": f"{summary['validation']['recall']:.4f}",
            "settings_hash": summary["settings_hash"],
            "git_sha": config.GIT_SHA,
            "mlflow_run_id": summary["best_run_id"],
            "input_schema": "list of raw URL strings",
        }
        for key, value in tags.items():
            client.set_model_version_tag(name, version, key, value)
        client.update_model_version(
            name, version,
            description=(f"v{semver}: {summary['estimator']} (FLAML AutoML) on data version "
                         f"{summary['data_version']} ({summary['data_version_name']}); flags phishing at "
                         f"score >= {summary['threshold']:.4f} (validation precision >= "
                         f"{config.TARGET_PRECISION})."))
        registered.append({"registry_version": int(version), "semver": semver,
                           "data_version": summary["data_version"], "estimator": summary["estimator"],
                           "val_average_precision": summary["validation"]["average_precision"]})

    champion_version = str(champion["registered_version"])
    client.set_registered_model_alias(config.REGISTERED_MODEL_NAME, config.CHAMPION_ALIAS, champion_version)
    result = {"name": config.REGISTERED_MODEL_NAME, "alias": config.CHAMPION_ALIAS,
              "champion_registry_version": int(champion_version), "versions": registered,
              "champion_rule": "highest validation PR-AUC; a tie goes to the lower data version"}
    write_json(config.STATE_DIR / "registered.json", result)
    print(f"Registered {registered}; alias {config.CHAMPION_ALIAS} -> version {champion_version}")
    return result


# =============================================================================
# 3. Export the champion for the Docker image, and the training reports
# =============================================================================

def export_champion() -> dict:
    """Load the champion from the registry and write it, with its metadata, to
    serving/model/ for the Docker image. Also writes the training reports."""
    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    client = MlflowClient(config.MLFLOW_TRACKING_URI)
    version = client.get_model_version_by_alias(config.REGISTERED_MODEL_NAME, config.CHAMPION_ALIAS)
    model = mlflow.sklearn.load_model(f"models:/{config.REGISTERED_MODEL_NAME}@{config.CHAMPION_ALIAS}")

    summaries = [read_json(config.STATE_DIR / f"automl_v{n}.json") for n in config.DATA_VERSIONS]
    champion = next(s for s in summaries if s["registered_version"] == int(version.version))

    config.SERVING_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model_path = config.SERVING_MODEL_DIR / "model.joblib"
    joblib.dump(model, model_path)
    info = {
        "registered_model": config.REGISTERED_MODEL_NAME,
        "registry_version": int(version.version),
        "alias": config.CHAMPION_ALIAS,
        "semver": version.tags["semver"],
        "candidate": version.tags["estimator"],
        "data_version": int(version.tags["data_version"]),
        "feature_version": version.tags["feature_version"],
        "threshold": float(version.tags["threshold"]),
        "run_id": version.run_id,
        "scikit_learn": sklearn.__version__,
        "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
        "max_url_length": config.MAX_URL_LENGTH,
        "max_urls_per_request": config.MAX_URLS_PER_REQUEST,
    }
    write_json(config.SERVING_MODEL_DIR / "model_info.json", info)

    # The champion's validation rows and scores are the monitoring baseline.
    config.MONITORING_DATA_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(champion["reference_file"], config.REFERENCE_FILE)
    write_training_reports(summaries, champion, info)
    print(f"Exported registry version {info['registry_version']} (v{info['semver']}, "
          f"{info['candidate']}, data version {info['data_version']})")
    return info


def write_training_reports(summaries: list[dict], champion: dict, info: dict) -> None:
    """The files in reports/ that describe training: comparison table, AutoML summary,
    every trial, the champion's confusion matrix and the training summary."""
    reports = config.REPORTS_DIR
    reports.mkdir(parents=True, exist_ok=True)
    comparison = pd.concat([pd.read_csv(s["comparison_file"]) for s in summaries])
    comparison.to_csv(reports / "model_comparison.csv", index=False)

    trials = pd.DataFrame([{**{k: v for k, v in t.items() if k != "config"}, "hyperparameters": t["config"]}
                           for s in summaries for t in s["trials"]])
    trials.to_csv(reports / "automl_trials.csv", index=False)
    figures.trials_figure([t for s in summaries for t in s["trials"]], reports / "figures" / "automl_trials.png")

    keep = ("data_version", "data_version_name", "estimator", "best_config", "threshold", "validation",
            "format_flag_subgroup", "baselines", "automl_trials", "automl_search_seconds",
            "automl_time_budget_s", "settings_hash", "registered_version", "parent_run_id", "best_run_id",
            "feature_version", "flaml_pipeline_ap_difference", "train_rows", "validation_rows")
    write_json(reports / "automl_summary.json", {str(s["data_version"]): {k: s[k] for k in keep} for s in summaries})

    shutil.copyfile(reports / "figures" / f"validation_confusion_matrix_v{champion['data_version']}.png",
                    reports / "figures" / "validation_confusion_matrix.png")
    registered = read_json(config.STATE_DIR / "registered.json")
    write_json(reports / "training_summary.json", {
        "data_versions": config.DATA_VERSIONS, "registered": registered, "served": info,
        "selection": {k: champion[k] for k in keep},
        "comparison": comparison.astype(object).where(comparison.notna(), None).to_dict("records")})
