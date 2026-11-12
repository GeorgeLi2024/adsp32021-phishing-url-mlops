#!/usr/bin/env python3
"""Parse the three DAGs with Airflow itself and check their shape.

    python tools/check_dags.py        (needs apache-airflow 3.4.0: see the CI "checks" job)

Catches, in seconds and before any container is built, a DAG file that does not import,
a task that is missing, or tasks wired in the wrong order. Run with an Airflow virtual
environment (the pipeline's own packages are not needed: DAG files only import Airflow).
"""

import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("AIRFLOW_HOME", tempfile.mkdtemp(prefix="airflow-home-"))
os.environ.setdefault("AIRFLOW__CORE__LOAD_EXAMPLES", "False")

try:
    from airflow.dag_processing.dagbag import DagBag
except ImportError:   # older module path
    from airflow.models.dagbag import DagBag

DAGS = Path(__file__).resolve().parent.parent / "dags"
sys.path.insert(0, str(DAGS))

TRAINING = ["ingest", "version_raw", "prepare_v1", "eda_v1", "automl_v1", "rollback_and_prepare_v2",
            "eda_v2", "automl_v2", "register", "export"]
MONITORING = ["check_api_health", "find_new_batches", "run_checks", "raise_alerts"]
BATCHES = ["clean_test", "random_values", "swapped_columns", "schema_change", "attacker_adaptation"]


def fail(message: str) -> None:
    """Report a problem and stop."""
    sys.exit(f"DAG check failed: {message}")


def main() -> None:
    """Load the DAG folder and assert every DAG, task and edge the pipeline relies on."""
    bag = DagBag(dag_folder=str(DAGS), include_examples=False)
    if bag.import_errors:
        fail(f"import errors: {bag.import_errors}")
    expected = {"phishing_training", "phishing_monitoring", "phishing_production_validation"}
    if set(bag.dags) != expected:
        fail(f"found {sorted(bag.dags)}, expected {sorted(expected)}")

    training = bag.dags["phishing_training"]
    if [task.task_id for task in training.topological_sort()] != TRAINING:
        fail("phishing_training tasks are not in the TA's data-versioning order")
    if training.schedule is not None:
        fail("phishing_training must be triggered, not scheduled")

    monitoring = bag.dags["phishing_monitoring"]
    if [task.task_id for task in monitoring.topological_sort()] != MONITORING:
        fail("phishing_monitoring tasks are out of order")
    if monitoring.max_active_runs != 1:
        fail("phishing_monitoring must allow one active run, so two runs never check the same batch")

    validation = bag.dags["phishing_production_validation"]
    ids = {task.task_id for task in validation.tasks}
    for batch in BATCHES:
        if f"monitor_{batch}" not in ids:
            fail(f"phishing_production_validation has no monitor_{batch} task")
    order = [task.task_id for task in validation.topological_sort()]
    if order.index("release_labels_clean_test") < order.index("send_clean_test"):
        fail("test labels must be released after the clean batch was sent")
    for batch in BATCHES[1:]:
        if order.index(f"make_{batch}") < order.index("monitor_clean_test"):
            fail(f"{batch} was built before the baseline validation finished")
    print(f"3 DAGs parsed: {len(training.tasks)} + {len(monitoring.tasks)} + {len(validation.tasks)} tasks, no import errors")


if __name__ == "__main__":
    main()
