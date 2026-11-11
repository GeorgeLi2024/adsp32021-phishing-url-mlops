"""Model Registry: semantic versions, the champion alias, and the serving export.

MLflow numbers registered versions 1, 2, 3, ... . Each version also gets a semantic
version tag (MAJOR.MINOR.PATCH, rule in config.py) and the version to deploy carries
the alias "champion". The serving image is built from whatever "champion" points to.
"""

import hashlib
import json

import joblib
import mlflow.sklearn
import sklearn
from mlflow import MlflowClient

from phishing import config


def next_semver(client: MlflowClient, this_version: str) -> str:
    """1.0.0 for the first registered version; otherwise the highest existing
    semantic version with MINOR raised by one (a retrained model, same input schema)."""
    existing = []
    for version in client.search_model_versions(f"name='{config.REGISTERED_MODEL_NAME}'"):
        tag = version.tags.get("semver")
        if version.version != this_version and tag:
            existing.append(tuple(int(part) for part in tag.split(".")))
    if not existing:
        return config.FIRST_SEMVER
    major, minor, _ = max(existing)
    return f"{major}.{minor + 1}.0"


def promote(selection: dict, data_versions: dict) -> dict:
    """Tag the newly registered version and point the champion alias at it."""
    client = MlflowClient(config.MLFLOW_TRACKING_URI)
    name, version = config.REGISTERED_MODEL_NAME, str(selection["registered_version"])
    semver = next_semver(client, version)
    tags = {
        "semver": semver,
        "candidate": selection["selected_candidate"],
        "threshold": f"{selection['threshold']:.6f}",
        "val_average_precision": f"{selection['validation']['average_precision']:.4f}",
        "val_recall_at_99_precision": f"{selection['validation']['recall']:.4f}",
        "urls_table_version": str(data_versions["prepared"]),
        "input_schema": "list of raw URL strings",
    }
    for key, value in tags.items():
        client.set_model_version_tag(name, version, key, value)
    client.update_model_version(
        name, version,
        description=(f"v{semver}: {selection['selected_candidate']} on urls table version "
                     f"{data_versions['prepared']}; flags phishing at score >= "
                     f"{selection['threshold']:.4f} (validation precision >= {config.TARGET_PRECISION})."))
    client.set_registered_model_alias(name, config.CHAMPION_ALIAS, version)
    return {"name": name, "version": version, "semver": semver, "alias": config.CHAMPION_ALIAS}


def export_champion() -> dict:
    """Load the champion from the registry and write it, with its metadata, to
    serving/model/ for the Docker image."""
    client = MlflowClient(config.MLFLOW_TRACKING_URI)
    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    version = client.get_model_version_by_alias(config.REGISTERED_MODEL_NAME, config.CHAMPION_ALIAS)
    model = mlflow.sklearn.load_model(f"models:/{config.REGISTERED_MODEL_NAME}@{config.CHAMPION_ALIAS}")

    config.SERVING_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model_path = config.SERVING_MODEL_DIR / "model.joblib"
    joblib.dump(model, model_path)
    info = {
        "registered_model": config.REGISTERED_MODEL_NAME,
        "registry_version": version.version,
        "alias": config.CHAMPION_ALIAS,
        "semver": version.tags["semver"],
        "candidate": version.tags["candidate"],
        "threshold": float(version.tags["threshold"]),
        "run_id": version.run_id,
        "scikit_learn": sklearn.__version__,
        "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
        "max_url_length": config.MAX_URL_LENGTH,
        "max_urls_per_request": config.MAX_URLS_PER_REQUEST,
    }
    (config.SERVING_MODEL_DIR / "model_info.json").write_text(json.dumps(info, indent=2))
    return info
