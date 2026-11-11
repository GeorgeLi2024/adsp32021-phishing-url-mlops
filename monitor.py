"""Monitoring job, orchestrated with Prefect.

    python monitor.py

Reads everything the deployed API has logged so far, compares each batch with the
validation baseline in Evidently, rebuilds the dashboard and writes the alerts.
production_validation.py runs the same step right after it sends its batches; this
script runs it on its own, so it can be scheduled while the API is in use.
"""

import json

import pandas as pd
from prefect import flow

from phishing import config, monitoring
from phishing.train import classification_metrics


@flow(name="phishing-url-monitoring")
def monitoring_flow() -> list[dict]:
    # The threshold of the model the container serves, and the validation numbers at
    # that threshold, are the baseline every batch is compared with.
    threshold = json.loads((config.SERVING_MODEL_DIR / "model_info.json").read_text())["threshold"]
    reference = pd.read_parquet(config.REFERENCE_FILE)
    baseline = classification_metrics(reference[config.TARGET], reference["score"], threshold)

    batches = list(dict.fromkeys(monitoring.load_log()["batch"]))  # in the order they arrived
    summary = monitoring.run_monitoring(batches, baseline)
    print(summary.to_string(index=False))
    return summary.to_dict("records")


if __name__ == "__main__":
    monitoring_flow()
