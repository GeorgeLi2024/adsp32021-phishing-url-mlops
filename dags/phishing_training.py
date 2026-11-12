"""Training DAG: from the raw archive to a registered, exported champion model.

Order (the sequence the course TA asked for for data versioning: clean base, change A,
EDA, model, roll back, change B, EDA, model, results):

  ingest -> version_raw -> prepare_v1 -> eda_v1 -> automl_v1
         -> rollback_and_prepare_v2 -> eda_v2 -> automl_v2 -> register -> export

Triggered by scripts/run_all.sh (or by hand from the Airflow UI); it has no schedule.
Each task runs one step of phishing/steps.py. Outputs: Delta Lake table `urls` versions
0 to 2, MLflow runs and registered model versions, the reports/ files, serving/model/.
"""

from datetime import timedelta

from airflow.providers.standard.operators.bash import BashOperator
from airflow.sdk import DAG

from _dag_helpers import DEFAULT_ARGS, START_DATE, step_command

AUTOML_TIMEOUT = timedelta(minutes=90)   # the search budget (AUTOML_TIME_BUDGET_S) plus features and logging

with DAG(
    dag_id="phishing_training",
    description="Ingest, version, prepare, AutoML, register and export the phishing URL model",
    schedule=None,
    start_date=START_DATE,
    catchup=False,
    max_active_runs=1,
    default_args=DEFAULT_ARGS,
    dagrun_timeout=timedelta(hours=3),
    tags=["mlops", "adsp32021", "training"],
    doc_md=__doc__,
) as dag:
    # The only task that uses the network, so the only one with retries.
    ingest = BashOperator(task_id="ingest", bash_command=step_command("ingest"),
                          retries=2, retry_delay=timedelta(seconds=30))
    version_raw = BashOperator(task_id="version_raw", bash_command=step_command("version_raw"))

    prepare_v1 = BashOperator(task_id="prepare_v1", bash_command=step_command("prepare_v1"))
    eda_v1 = BashOperator(task_id="eda_v1", bash_command=step_command("eda_v1"))
    automl_v1 = BashOperator(task_id="automl_v1", bash_command=step_command("automl_v1"),
                             execution_timeout=AUTOML_TIMEOUT)

    # Roll back to urls version 0, then apply the second change (scheme and www removed).
    rollback_and_prepare_v2 = BashOperator(task_id="rollback_and_prepare_v2",
                                           bash_command=step_command("prepare_v2"))
    eda_v2 = BashOperator(task_id="eda_v2", bash_command=step_command("eda_v2"))
    automl_v2 = BashOperator(task_id="automl_v2", bash_command=step_command("automl_v2"),
                             execution_timeout=AUTOML_TIMEOUT)

    register = BashOperator(task_id="register", bash_command=step_command("register"))
    export = BashOperator(task_id="export", bash_command=step_command("export"))

    (ingest >> version_raw >> prepare_v1 >> eda_v1 >> automl_v1
     >> rollback_and_prepare_v2 >> eda_v2 >> automl_v2 >> register >> export)
