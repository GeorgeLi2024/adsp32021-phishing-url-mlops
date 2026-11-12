"""Shared pieces of the three DAG files.

Airflow runs in its own Python environment (as shipped); the pipeline code and its
packages are in a second environment, /opt/ml-venv (docker/airflow.Dockerfile). A task is
therefore one shell command that runs one pipeline step in that environment, and the DAG
files import nothing from the pipeline: they only describe order, retries and timeouts.
"""

from datetime import datetime, timedelta

ML_PYTHON = "/opt/ml-venv/bin/python"
PROJECT_DIR = "/opt/project"
START_DATE = datetime(2026, 11, 1)


def step_command(step: str, *arguments: str) -> str:
    """Shell command that runs `python -m phishing.steps <step> [arguments]` in the
    pipeline environment, from the project folder."""
    command = f"cd {PROJECT_DIR} && {ML_PYTHON} -m phishing.steps {step}"
    return " ".join([command, *arguments])


# Settings every task shares: no automatic retry (a step is deterministic; the one that
# touches the network, ingest, overrides this), and a ceiling so a hung step fails the run.
DEFAULT_ARGS = {"retries": 0, "execution_timeout": timedelta(minutes=45)}
