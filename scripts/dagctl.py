#!/usr/bin/env python3
"""Small helper around `docker compose` and the Airflow CLI, used by scripts/run_all.sh.

    dagctl.py wait-http URL [--timeout S]       wait until a URL answers with HTTP 200
    dagctl.py wait-stack [--timeout S]          wait for Airflow, MLflow and the three DAGs
    dagctl.py run DAG [--conf JSON] [--timeout S]   unpause, trigger and wait for a DAG run
    dagctl.py unpause DAG                       unpause a DAG
    dagctl.py wait-scheduled DAG [--unpause] [--timeout S]  require a fresh scheduled success

Only the Python standard library is used, so it runs on a machine with nothing installed
but Python 3 and Docker. Airflow commands run inside the scheduler container.
"""

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS_FILE = ROOT / "reports" / "airflow_runs.json"
LOG_DIR = ROOT / ".runtime" / "airflow-logs"
EXPECTED_DAGS = ["phishing_training", "phishing_production_validation", "phishing_monitoring"]
TERMINAL = ("success", "failed")


# =============================================================================
# 1. Running commands
# =============================================================================

def airflow(*args: str, check: bool = True) -> str:
    """Run an Airflow CLI command in the scheduler container and return its stdout."""
    command = ["docker", "compose", "exec", "-T", "airflow-scheduler", "airflow", *args]
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
    if check and result.returncode != 0:
        raise RuntimeError(f"{' '.join(command)} failed ({result.returncode}):\n{result.stdout}\n{result.stderr}")
    return result.stdout


def airflow_json(*args: str, require_json: bool = False) -> list[dict]:
    """Run an Airflow CLI command with `-o json` and parse its table. Warnings printed
    before the JSON are skipped."""
    lines = airflow(*args, "-o", "json").splitlines()
    for start, line in enumerate(lines):
        if line.lstrip().startswith(("[", "{")):
            try:
                parsed = json.loads("\n".join(lines[start:]))
            except json.JSONDecodeError:
                continue
            return parsed if isinstance(parsed, list) else [parsed]
    if require_json:
        raise RuntimeError(f"Airflow did not return valid JSON for {' '.join(args)}")
    return []


def wait_http(url: str, timeout: int) -> None:
    """Poll a URL every 3 seconds until it answers 200, or exit after `timeout` seconds."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=5) as response:
                if response.status == 200:
                    print(f"{url} is up")
                    return
        except (urllib.error.URLError, OSError):
            pass
        time.sleep(3)
    sys.exit(f"Timed out after {timeout}s waiting for {url}")


# =============================================================================
# 2. Waiting for the stack
# =============================================================================

def wait_stack(timeout: int) -> None:
    """Wait for the Airflow API server, MLflow and the registration of the three DAGs."""
    wait_http("http://localhost:8080/api/v2/monitor/health", timeout)
    wait_http(f"http://localhost:{os.environ.get('MLFLOW_PORT', '5001')}/health", timeout)
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            registered = {row["dag_id"] for row in airflow_json("dags", "list")}
        except RuntimeError as error:
            print("dags list not ready yet:", str(error).splitlines()[0])
            registered = set()
        if set(EXPECTED_DAGS) <= registered:
            print("DAGs registered:", ", ".join(EXPECTED_DAGS))
            return
        errors = airflow("dags", "list-import-errors", check=False).strip()
        if errors and "No data found" not in errors:
            print("Import errors reported by Airflow:\n" + errors)
        time.sleep(5)
    sys.exit(f"Timed out after {timeout}s waiting for the DAGs {EXPECTED_DAGS}")


# =============================================================================
# 3. Running a DAG
# =============================================================================

def task_states(dag_id: str, run_id: str) -> dict[str, str]:
    """State of every task instance of one DAG run."""
    rows = airflow_json("tasks", "states-for-dag-run", dag_id, run_id)
    return {row["task_id"]: row["state"] for row in rows}


def record_run(dag_id: str, run_id: str, state: str) -> None:
    """Append the run to reports/airflow_runs.json (the screenshot script reads it)."""
    runs = json.loads(RUNS_FILE.read_text()) if RUNS_FILE.exists() else []
    runs = [run for run in runs if run["run_id"] != run_id]
    runs.append({"dag_id": dag_id, "run_id": run_id, "state": state,
                 "finished": datetime.now(timezone.utc).isoformat(timespec="seconds")})
    RUNS_FILE.parent.mkdir(parents=True, exist_ok=True)
    RUNS_FILE.write_text(json.dumps(runs, indent=2))


def print_failure(dag_id: str, run_id: str) -> None:
    """Print the state of every task and the tail of the log of each failed task."""
    states = task_states(dag_id, run_id)
    for task, state in states.items():
        print(f"  {task:34s} {state}")
    for task, state in states.items():
        if state != "failed":
            continue
        logs = sorted(LOG_DIR.glob(f"dag_id={dag_id}/run_id={run_id}/task_id={task}/attempt=*.log"))
        if logs:
            tail = logs[-1].read_text(errors="replace").splitlines()[-60:]
            print(f"\n----- last lines of the log of {task} -----")
            print("\n".join(tail))


def run_dag(dag_id: str, conf: str, timeout: int) -> None:
    """Unpause a DAG, trigger one run and wait for it. Exit status 1 if the run fails."""
    deadline = time.time() + 300
    while dag_id not in {row["dag_id"] for row in airflow_json("dags", "list")}:
        if time.time() > deadline:
            sys.exit(f"DAG {dag_id} was not registered within 300s")
        time.sleep(5)
    airflow("dags", "unpause", dag_id)
    run_id = f"{dag_id}__{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}"
    airflow("dags", "trigger", dag_id, "--run-id", run_id, "--conf", conf)
    print(f"Triggered {dag_id}, run {run_id}", flush=True)

    started, last_report, last_states = time.time(), 0.0, {}
    while True:
        runs = [row for row in airflow_json("dags", "list-runs", dag_id) if row["run_id"] == run_id]
        state = runs[0]["state"] if runs else "unknown"
        if state in TERMINAL:
            break
        if time.time() - started > timeout:
            print_failure(dag_id, run_id)
            sys.exit(f"{dag_id} did not finish within {timeout}s (state {state})")
        if time.time() - last_report > 30:
            states = task_states(dag_id, run_id)
            if states != last_states:   # report only when a task changed state
                print(f"[{int(time.time() - started):5d}s] {state}: " + ", ".join(
                    f"{task}={task_state}" for task, task_state in states.items() if task_state != "success"
                ) + f" ({sum(s == 'success' for s in states.values())}/{len(states)} tasks done)", flush=True)
                last_states = states
            last_report = time.time()
        time.sleep(10)

    record_run(dag_id, run_id, state)
    print(f"{dag_id} run {run_id} finished: {state} after {int(time.time() - started)}s")
    if state != "success":
        print_failure(dag_id, run_id)
        sys.exit(1)


def wait_scheduled(dag_id: str, timeout: int, *, unpause: bool = False) -> None:
    """Require a successful scheduled monitoring run created after the baseline."""
    list_args = ("dags", "list-runs", dag_id)
    previous = {row["run_id"] for row in airflow_json(*list_args, require_json=True)}
    if unpause:
        airflow("dags", "unpause", dag_id)

    deadline = time.time() + timeout
    while time.time() < deadline:
        runs = [
            row for row in airflow_json(*list_args, require_json=True)
            if row["run_id"].startswith("scheduled__")
            and row["run_id"] not in previous
            and row["state"] in TERMINAL
        ]
        if runs:
            # A recovery visible in the same poll cannot clear a failed health check.
            run = next((row for row in runs if row["state"] == "failed"), runs[0])
            run_id, state = run["run_id"], run["state"]
            print(f"Scheduled run of {dag_id}: {run_id} {state}")
            record_run(dag_id, run_id, state)
            if state != "success":
                print_failure(dag_id, run_id)
                sys.exit(1)
            return
        time.sleep(15)
    sys.exit(f"No successful scheduled run of {dag_id} within {timeout}s")


# =============================================================================
# 4. Command line
# =============================================================================

def main() -> None:
    """Parse the command line and run the chosen command."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    http = sub.add_parser("wait-http")
    http.add_argument("url")
    http.add_argument("--timeout", type=int, default=300)
    stack = sub.add_parser("wait-stack")
    stack.add_argument("--timeout", type=int, default=600)
    run = sub.add_parser("run")
    run.add_argument("dag_id")
    run.add_argument("--conf", default="{}")
    run.add_argument("--timeout", type=int, default=3600)
    unpause = sub.add_parser("unpause")
    unpause.add_argument("dag_id")
    scheduled = sub.add_parser("wait-scheduled")
    scheduled.add_argument("dag_id")
    scheduled.add_argument("--unpause", action="store_true")
    scheduled.add_argument("--timeout", type=int, default=600)
    args = parser.parse_args()

    if args.command == "wait-http":
        wait_http(args.url, args.timeout)
    elif args.command == "wait-stack":
        wait_stack(args.timeout)
    elif args.command == "run":
        run_dag(args.dag_id, args.conf, args.timeout)
    elif args.command == "unpause":
        airflow("dags", "unpause", args.dag_id)
        print(f"{args.dag_id} unpaused")
    else:
        wait_scheduled(args.dag_id, args.timeout, unpause=args.unpause)


if __name__ == "__main__":
    main()
