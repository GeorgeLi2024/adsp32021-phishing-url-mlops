"""Production validation DAG: baseline validation, drift simulation, anomaly verification.

  reset_state -> prepare_clean_batch -> send_clean_test -> release_labels_clean_test
            -> compare_with_baseline -> monitor_clean_test
            -> for each corruption: make_<batch> -> send_<batch> [-> release_labels_<batch>]
                                    -> monitor_<batch>
            -> summarize

The clean test set is sent to the deployed API first, and only then are its labels
released: this is the first use of the test split anywhere in the project. Each of the
four corrupted copies is made from version 0 of the Delta table `production_batches`,
sent to the API, and checked by triggering the monitoring DAG for that batch. A monitoring
run that finds an anomaly is red; here that is the expected outcome, so the trigger task
accepts a failed run (the outcome is asserted by tools/check_alerts.py, not by Airflow).
"""

from datetime import timedelta

from airflow.providers.standard.operators.bash import BashOperator
from airflow.providers.standard.operators.trigger_dagrun import TriggerDagRunOperator
from airflow.sdk import DAG

from _dag_helpers import DEFAULT_ARGS, START_DATE, step_command

CLEAN = "clean_test"
CORRUPTIONS = ["random_values", "swapped_columns", "schema_change", "attacker_adaptation"]
LABELLED = {CLEAN, "attacker_adaptation"}      # batches whose labels arrive after scoring


def monitor(batch: str) -> TriggerDagRunOperator:
    """Run the monitoring DAG for one batch and wait for it. The run is allowed to end
    red (an alert is the point), but not to hang or to be skipped."""
    return TriggerDagRunOperator(
        task_id=f"monitor_{batch}",
        trigger_dag_id="phishing_monitoring",
        conf={"batch": batch},
        wait_for_completion=True,
        poke_interval=10,
        allowed_states=["success", "failed"],
        failed_states=[],
        # If a slow trigger call is retried, the retry finds the run the first call created.
        # Resetting that run (instead of failing the task) keeps the wait on the same batch.
        reset_dag_run=True,
    )


with DAG(
    dag_id="phishing_production_validation",
    description="Send the clean and corrupted test batches to the deployed API and verify the monitoring",
    schedule=None,
    start_date=START_DATE,
    catchup=False,
    max_active_runs=1,
    default_args=DEFAULT_ARGS,
    dagrun_timeout=timedelta(hours=2),
    tags=["mlops", "adsp32021", "validation"],
    doc_md=__doc__,
) as dag:
    reset = BashOperator(task_id="reset_state", bash_command=step_command("val_reset"))
    prepare_clean = BashOperator(task_id="prepare_clean_batch", bash_command=step_command("val_prepare_clean"))
    send_clean = BashOperator(task_id=f"send_{CLEAN}", bash_command=step_command("val_send", CLEAN))
    release_clean = BashOperator(task_id=f"release_labels_{CLEAN}", bash_command=step_command("val_release", CLEAN))
    compare = BashOperator(task_id="compare_with_baseline", bash_command=step_command("val_compare"))
    previous = monitor(CLEAN)
    reset >> prepare_clean >> send_clean >> release_clean >> compare >> previous

    for batch in CORRUPTIONS:
        make = BashOperator(task_id=f"make_{batch}", bash_command=step_command("val_make", batch))
        send = BashOperator(task_id=f"send_{batch}", bash_command=step_command("val_send", batch))
        previous >> make >> send
        last = send
        if batch in LABELLED:
            release = BashOperator(task_id=f"release_labels_{batch}",
                                   bash_command=step_command("val_release", batch))
            send >> release
            last = release
        check = monitor(batch)
        last >> check
        previous = check

    summarize = BashOperator(task_id="summarize", bash_command=step_command("val_summarize"))
    previous >> summarize
