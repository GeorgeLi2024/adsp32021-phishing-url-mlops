"""Consistency of the stack files: compose, Dockerfiles, requirements, DAGs, workflow and scripts.

These tests read files only. They catch the mistakes that otherwise surface 20 minutes into
a pipeline run: a bind mount of a folder that does not exist, a DAG calling a step that was
renamed, a package pinned differently in the training and serving images.
"""

import re
from pathlib import Path

import yaml

from phishing import steps

ROOT = Path(__file__).resolve().parents[2]


def compose():
    """The parsed docker-compose.yml."""
    return yaml.safe_load((ROOT / "docker-compose.yml").read_text())


def pins(path):
    """name -> version for every `name==version` line of a requirements file (extras ignored)."""
    found = {}
    for line in (ROOT / path).read_text().splitlines():
        match = re.match(r"^([A-Za-z0-9_.\-]+)(\[[^\]]*\])?==([^\s#]+)", line)
        if match:
            found[match.group(1).lower()] = match.group(3)
    return found


def test_compose_services_and_profiles():
    """Core services always start; the API and the dashboard wait for the exported model (profile serve)."""
    services = compose()["services"]
    assert {"postgres", "mlflow", "airflow-init", "airflow-apiserver", "airflow-scheduler", "airflow-dag-processor",
            "api", "evidently-ui"} <= set(services)
    assert services["api"]["profiles"] == ["serve"] and services["evidently-ui"]["profiles"] == ["serve"]
    assert all("profiles" not in services[name] for name in ("postgres", "mlflow", "airflow-scheduler"))


def test_compose_files_and_folders_it_mounts_or_builds_exist():
    """Every host path the stack needs at start exists in the repository (generated folders excepted)."""
    for name, service in compose()["services"].items():
        build = service.get("build")
        if build:
            assert (ROOT / build["dockerfile"]).exists(), f"{name}: {build['dockerfile']}"
        for volume in service.get("volumes", []):
            source = volume.split(":")[0]
            if source.startswith("./") and not source.startswith("./.runtime"):
                assert (ROOT / source).exists(), f"{name} mounts {source}"


def test_services_find_each_other_by_name():
    """The addresses in the environment name services that exist and ports they publish."""
    spec = compose()
    env = spec["x-airflow-common"]["environment"]
    assert env["MLFLOW_TRACKING_URI"] == "http://mlflow:5000" and "mlflow" in spec["services"]
    assert env["API_URL"] == "http://api:8000" and "api" in spec["services"]
    assert env["AIRFLOW__CORE__EXECUTION_API_SERVER_URL"].startswith("http://airflow-apiserver:8080")
    assert "mlflow:5000" in spec["services"]["mlflow"]["environment"]["MLFLOW_SERVER_ALLOWED_HOSTS"]
    assert env["PHISHING_RUNTIME_DIR"] == "/opt/project/.runtime"
    published = {name: service.get("ports", []) for name, service in spec["services"].items()}
    # The demo stack has no login, so every port is published on the loopback address only.
    assert published["airflow-apiserver"] == ["127.0.0.1:8080:8080"]
    assert published["mlflow"] == ["127.0.0.1:${MLFLOW_PORT:-5001}:5000"]
    assert published["api"] == ["127.0.0.1:8000:8000"] and published["evidently-ui"] == ["127.0.0.1:8001:8001"]


def test_dockerfiles_copy_files_that_exist():
    """The API image copies only files in the repository (the exported model is created by the pipeline)."""
    for dockerfile in ("Dockerfile", "docker/airflow.Dockerfile"):
        for line in (ROOT / dockerfile).read_text().splitlines():
            match = re.match(r"^COPY\s+(\S+(?:\s+\S+)*?)\s+\S+$", line)
            if match:
                for source in match.group(1).split():
                    assert source == "serving/model/" or (ROOT / source).exists(), f"{dockerfile}: {source}"


def test_every_requirement_is_pinned_and_the_images_agree():
    """Training and serving use the same release of every package that the saved model depends on."""
    for path in ("requirements.txt", "requirements-dev.txt", "serving/requirements.txt"):
        for line in (ROOT / path).read_text().splitlines():
            line = line.strip()
            if line and not line.startswith(("#", "-r")):
                assert "==" in line, f"{path}: {line} is not pinned"
    training, serving = pins("requirements.txt"), pins("serving/requirements.txt")
    for package in ("scikit-learn", "lightgbm", "xgboost", "numpy", "scipy", "pandas", "joblib"):
        assert training[package] == serving[package], package
    assert int(training["xgboost"].split(".")[0]) < 3, "flaml[automl] requires xgboost below 3"


def test_the_dashboard_image_pins_the_pandas_and_numpy_of_the_pipeline():
    """evidently 0.7.23 fails to import with an unpinned (newer) pandas, so the UI image pins what the pipeline uses."""
    training = pins("requirements.txt")
    dockerfile = (ROOT / "docker" / "evidently.Dockerfile").read_text()
    for package in ("evidently", "pandas", "numpy"):
        assert f"{package}=={training[package]}" in dockerfile, package


def test_dags_call_steps_that_exist():
    """Every step name in a DAG file is a step phishing/steps.py can run."""
    known = set(steps.SIMPLE_STEPS) | steps.VALIDATION_STEPS | steps.MONITORING_STEPS
    used = set()
    for dag_file in (ROOT / "dags").glob("phishing_*.py"):
        used |= set(re.findall(r'step_command\(\s*f?"([a-z_0-9]+)"', dag_file.read_text()))
    assert used and used <= known, used - known


def test_workflow_has_the_designed_jobs_and_limits():
    """checks then pipeline, every job has a timeout, the pipeline runs run_all.sh and always uploads its evidence."""
    workflow = yaml.safe_load((ROOT / ".github" / "workflows" / "mlops-pipeline.yml").read_text())
    jobs = workflow["jobs"]
    assert set(jobs) == {"checks", "pipeline"}
    assert jobs["pipeline"]["needs"] == "checks"
    assert all("timeout-minutes" in job for job in jobs.values())
    steps_by_run = [step.get("run", "") for step in jobs["pipeline"]["steps"]]
    assert "./scripts/run_all.sh" in steps_by_run
    upload = next(step for step in jobs["pipeline"]["steps"] if "upload-artifact" in step.get("uses", ""))
    assert upload["if"] == "always()" and upload["with"]["name"] == "evidence-${{ github.run_number }}"


def test_scripts_only_call_files_that_exist():
    """run_all.sh and the workflow name scripts and tools that are in the repository."""
    text = (ROOT / "scripts" / "run_all.sh").read_text() + (ROOT / ".github" / "workflows" / "mlops-pipeline.yml").read_text()
    for path in set(re.findall(r"\b((?:scripts|tools|tests)/[A-Za-z0-9_\-]+\.(?:py|sh))", text)):
        assert (ROOT / path).exists(), path
