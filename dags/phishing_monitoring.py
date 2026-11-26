"""Monitoring DAG: is the deployed model healthy, and did the data or the model change?

Runs every five minutes for closed request windows and ready demo batches. The validation
DAG also triggers it with the name of a single demo batch. Tasks:

  check_api_health -> find_new_batches -> run_checks -> raise_alerts

`run_checks` compares closed windows and fully received batches with the baseline (Evidently
snapshots, dashboard, HTML reports). `raise_alerts` fails when any check failed, so a
run with an anomaly is red in the Airflow grid; the alerts themselves are in
reports/monitoring/alerts.json and in the task log as ALERT lines.
"""

from datetime import timedelta

from airflow.providers.standard.operators.bash import BashOperator
from airflow.sdk import DAG

from _dag_helpers import DEFAULT_ARGS, START_DATE, step_command

with DAG(
    dag_id="phishing_monitoring",
    description="Scheduled health, drift and performance checks of the deployed phishing URL API",
    schedule="*/5 * * * *",
    start_date=START_DATE,
    catchup=False,
    max_active_runs=1,          # one run at a time, so two runs never check the same batch
    default_args=DEFAULT_ARGS,
    dagrun_timeout=timedelta(minutes=20),
    tags=["mlops", "adsp32021", "monitoring"],
    doc_md=__doc__,
) as dag:
    check_api_health = BashOperator(task_id="check_api_health", bash_command=step_command("mon_health"))
    find_new_batches = BashOperator(task_id="find_new_batches", bash_command=step_command("mon_find"))
    # A scheduled run has no batch name and checks every new batch; a triggered run names one.
    run_checks = BashOperator(
        task_id="run_checks",
        bash_command=step_command("mon_run", "{{ (dag_run.conf or {}).get('batch', '') }}"),
    )
    raise_alerts = BashOperator(task_id="raise_alerts", bash_command=step_command("mon_raise"))

    check_api_health >> find_new_batches >> run_checks >> raise_alerts
