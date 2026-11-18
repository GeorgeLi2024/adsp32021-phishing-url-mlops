"""Reading the trials of a FLAML search back from its training log.

FLAML writes one JSON line per trial (estimator, hyperparameters, validation loss, time;
every trial, because `log_type` is "all") and a few checkpoint lines that only name the best
record. The AutoML step logs every trial to MLflow from these records after the search.
"""

import json
import math
from pathlib import Path


def flatten_config(trial_config: dict) -> dict:
    """FLAML nests the hyperparameters under "ml" for some learners; return them flat."""
    flat = trial_config.get("ml", trial_config)
    return {str(key): value for key, value in flat.items()}


def read_flaml_log(path) -> list[dict]:
    """The trials in FLAML's training log, in the order they ran. FLAML's metric `ap` is
    stored as a loss (1 - average precision), so the PR-AUC is 1 - validation_loss."""
    trials = []
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if "learner" not in record:      # checkpoint lines only name the best record
            continue
        if not math.isfinite(float(record["validation_loss"])):    # a failed trial is logged with an infinite loss
            continue
        trials.append({"record_id": int(record["record_id"]), "learner": record["learner"],
                       "val_average_precision": 1.0 - float(record["validation_loss"]),
                       "trial_time": float(record["trial_time"]),
                       "wall_clock_time": float(record["wall_clock_time"]),
                       "sample_size": record.get("sample_size"),
                       "config": flatten_config(record["config"])})
    return trials


def best_trial(trials: list[dict]) -> dict:
    """Highest validation PR-AUC; an exact tie goes to the earlier (cheaper) trial."""
    return max(trials, key=lambda t: (t["val_average_precision"], -t["record_id"]))
