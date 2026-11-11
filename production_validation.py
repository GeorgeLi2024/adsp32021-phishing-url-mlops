"""Production validation and drift simulation against the deployed API.

    python production_validation.py        (the API container must be running)

1. Baseline validation: the held-out test URLs, untouched until now, are sent to the
   API. Its scores are compared with the registered model run offline, the test
   labels are released, and test performance is compared with the validation
   baseline. The monitoring should raise no alert on this batch.
2. Drift simulation: four corrupted copies of the test batch are sent:
     random_values        30% of URLs replaced by random strings of 300-4,000 characters
     swapped_columns      the row-id and URL columns swapped, so ids arrive as URLs
     schema_change        the input column renamed, so the request field changes
     attacker_adaptation  phishing URLs rewritten to the https://www.<host>/ format
                          that legitimate URLs have (concept drift; labels known)
   Each copy is made from the clean batch (version 0 of the batches table) and saved
   as the next version, so every batch can be reloaded later.
3. Monitoring: Evidently compares every batch with the baseline, updates the
   dashboard and writes the alerts (phishing/monitoring.py).
"""

import json
import string

import matplotlib
import mlflow.sklearn
import numpy as np
import pandas as pd
import requests

from phishing import config, data, monitoring
from phishing.train import classification_metrics, confusion_figure, all_format_flags

matplotlib.use("Agg")
RNG = np.random.default_rng(config.SEED)


# =============================================================================
# 1. Sending a batch to the API
# =============================================================================

def request_body(batch: pd.DataFrame) -> tuple[str, list[str]]:
    """Build the request the way the upstream client does: the second column of the
    batch file holds the inputs, and its name (plural) is the JSON field."""
    column = batch.columns[1]
    return column + "s", batch[column].astype(str).tolist()


def send_batch(name: str, batch: pd.DataFrame) -> pd.DataFrame:
    """Send the batch in chunks; return one row per input with the API's answer."""
    field, values = request_body(batch)
    answers = []
    for start in range(0, len(values), config.API_BATCH_SIZE):
        chunk = values[start:start + config.API_BATCH_SIZE]
        response = requests.post(f"{config.API_URL}/predict", json={field: chunk},
                                 headers={"X-Batch-Id": name}, timeout=60)
        if response.status_code == 200:
            answers += response.json()["predictions"]
        else:  # the whole request was refused
            answers += [{"url": value, "phishing_probability": None, "is_phishing": None,
                         "error": f"HTTP {response.status_code}"} for value in chunk]
    result = pd.DataFrame(answers)
    print(f"{name:20s} sent {len(values):6d}, scored {result['phishing_probability'].notna().sum():6d}, "
          f"rejected {result['error'].notna().sum():6d}")
    return result


def release_labels(name: str, batch: pd.DataFrame) -> None:
    """True labels arrive after scoring; monitoring joins them on the URL sent."""
    config.LABELS_DIR.mkdir(parents=True, exist_ok=True)
    batch[["url", config.TARGET]].to_parquet(config.LABELS_DIR / f"{name}.parquet", index=False)


# =============================================================================
# 2. The corrupted copies
# =============================================================================

def random_values(clean: pd.DataFrame) -> pd.DataFrame:
    batch = clean.copy()
    rows = RNG.choice(len(batch), size=int(0.3 * len(batch)), replace=False)
    alphabet = np.array(list(string.ascii_letters + string.digits + string.punctuation))
    batch.loc[rows, "url"] = ["".join(RNG.choice(alphabet, size=RNG.integers(300, 4001)))
                              for _ in rows]
    return batch


def swapped_columns(clean: pd.DataFrame) -> pd.DataFrame:
    batch = clean.copy()
    batch[["row_id", "url"]] = clean[["url", "row_id"]].to_numpy()
    return batch


def schema_change(clean: pd.DataFrame) -> pd.DataFrame:
    return clean.rename(columns={"url": "link"})


def attacker_adaptation(clean: pd.DataFrame) -> pd.DataFrame:
    """Phishing URLs take the legitimate format: https, a www. host and no path."""
    batch = clean.copy()
    phishing = batch[config.TARGET] == 1
    hosts = batch.loc[phishing, "url"].str.extract(r"^[a-zA-Z]+://([^/?#]+)")[0]
    hosts = hosts.str.replace(r"^www\.", "", regex=True)
    batch.loc[phishing, "url"] = "https://www." + hosts
    # Rewriting can make two URLs identical; keep one so labels match one-to-one.
    return batch.dropna(subset=["url"]).drop_duplicates("url").reset_index(drop=True)


SCENARIOS = {"random_values": random_values, "swapped_columns": swapped_columns,
             "schema_change": schema_change, "attacker_adaptation": attacker_adaptation}
LABELLED = {"clean_test", "attacker_adaptation"}


# =============================================================================
# 3. Run
# =============================================================================

def main() -> None:
    health = requests.get(f"{config.API_URL}/health", timeout=10).json()
    print("API health:", health)
    threshold = health["threshold"]
    if config.PREDICTION_LOG.exists():  # start each validation run with an empty log
        config.PREDICTION_LOG.unlink()

    # Clean batch: the test split of the prepared data, saved as batches version 0.
    prepared = data.load_version(config.URLS_TABLE, config.PREPARED_DATA_VERSION)
    clean = prepared[prepared["split"] == "test"][["row_id", "url", config.TARGET]].reset_index(drop=True)
    versions = {"clean_test": data.save_version(config.BATCHES_TABLE, clean,
                                                "clean test batch (held-out test split)")}
    for name, corrupt in SCENARIOS.items():
        base = data.load_version(config.BATCHES_TABLE, versions["clean_test"])  # roll back
        versions[name] = data.save_version(config.BATCHES_TABLE, corrupt(base),
                                           f"{name}: made from version {versions['clean_test']}")

    results = {}
    for name, version in versions.items():
        batch = data.load_version(config.BATCHES_TABLE, version)
        results[name] = send_batch(name, batch)
        if name in LABELLED:
            release_labels(name, batch)

    # Baseline validation 1: the API returns exactly what the registered model returns offline.
    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    offline_model = mlflow.sklearn.load_model(
        f"models:/{config.REGISTERED_MODEL_NAME}@{config.CHAMPION_ALIAS}")
    offline = offline_model.predict_proba(clean["url"])[:, 1]
    api = results["clean_test"]["phishing_probability"].to_numpy(dtype=float)
    agreement = {"rows": len(clean), "max_abs_score_difference": float(np.max(np.abs(api - offline))),
                 "same_flag": int(((api >= threshold) == (offline >= threshold)).sum())}

    # Baseline validation 2: test performance (labels used for the first time) vs validation.
    reference = pd.read_parquet(config.REFERENCE_FILE)
    baseline = classification_metrics(reference[config.TARGET], reference["score"], threshold)
    test = classification_metrics(clean[config.TARGET], api, threshold)
    flags = all_format_flags(clean["url"])
    test_subgroup = classification_metrics(clean[config.TARGET][flags], api[flags], threshold)
    figures = config.REPORTS_DIR / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    confusion_figure(test, figures / "test_confusion_matrix.png",
                     f"Test set through the API, threshold {threshold:.3f}")

    attacker = results["attacker_adaptation"]
    attacker_labels = data.load_version(config.BATCHES_TABLE, versions["attacker_adaptation"])
    attacker_metrics = classification_metrics(
        attacker_labels[config.TARGET], attacker["phishing_probability"].to_numpy(dtype=float), threshold)

    # Monitoring over all batches, in the order sent.
    summary = monitoring.run_monitoring(list(versions), baseline)
    print(summary.to_string(index=False))

    report = {"api_health": health, "batch_versions": versions,
              "batch_table_history": data.table_history(config.BATCHES_TABLE),
              "api_vs_offline": agreement,
              "validation_baseline": baseline, "test": test,
              "test_format_flag_subgroup": test_subgroup,
              "attacker_adaptation": attacker_metrics,
              "monitoring_summary": summary.to_dict("records")}
    (config.REPORTS_DIR / "production_validation.json").write_text(
        json.dumps(report, indent=2, default=float))
    print(json.dumps({k: report[k] for k in ("api_vs_offline", "validation_baseline", "test")},
                     indent=2, default=float))


if __name__ == "__main__":
    main()
