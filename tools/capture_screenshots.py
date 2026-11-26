#!/usr/bin/env python3
"""Screenshots of the live web pages of the stack (Airflow, MLflow, API docs, Evidently).

    python tools/capture_screenshots.py

Runs in the GitHub Actions job against the stack that scripts/run_all.sh left running,
with Playwright driving the Google Chrome that the runner already has (no browser
download). Needs `pip install playwright` and Chrome; it is not part of the local
reproduction (README), only of the evidence the CI run uploads.

Every picture is taken at 1500 x 950 with device scale 2, so text stays readable when the
slide deck places it large. A page that fails is reported (not hidden): the result of every
picture is written to reports/screenshots/_capture_report.json and failures are printed as
GitHub warnings; the exit status is 1 if any picture is missing.
"""

import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "reports" / "screenshots"
AIRFLOW, MLFLOW, API, EVIDENTLY = ("http://localhost:8080", f"http://localhost:{os.environ.get('MLFLOW_PORT', '5001')}",
                                   "http://localhost:8000", "http://localhost:8001")
# Same as PROJECT_NAME in phishing/config.py (this tool runs on the host without that package).
PROJECT_NAME = "Phishing URL classifier"
EXPERIMENT = "phishing-url-detection"
MODEL = "phishing-url-classifier"


# =============================================================================
# 1. Looking up what to open
# =============================================================================

def get_json(url: str):
    """Fetch and parse a JSON document, or None when the page is not JSON or not there."""
    try:
        with urllib.request.urlopen(url, timeout=20) as response:
            return json.loads(response.read())
    except (urllib.error.URLError, json.JSONDecodeError, OSError):
        return None


def latest_run(dag_id: str) -> str | None:
    """The newest recorded run id of a DAG (written by scripts/dagctl.py)."""
    runs_file = ROOT / "reports" / "airflow_runs.json"
    runs = json.loads(runs_file.read_text()) if runs_file.exists() else []
    matching = [run["run_id"] for run in runs if run["dag_id"] == dag_id]
    return matching[-1] if matching else None


def mlflow_experiment_id() -> str | None:
    """Id of the project's experiment in the MLflow server."""
    query = urllib.parse.urlencode({"experiment_name": EXPERIMENT})
    found = get_json(f"{MLFLOW}/api/2.0/mlflow/experiments/get-by-name?{query}")
    return found["experiment"]["experiment_id"] if found else None


def evidently_project_id() -> str | None:
    """Id of the batch dashboard project in the Evidently UI (the API path differs by version)."""
    for path in ("/api/v2/projects", "/api/projects"):
        projects = get_json(EVIDENTLY + path)
        if isinstance(projects, dict):
            projects = projects.get("projects") or projects.get("items")
        # Two projects exist: the demo batches and the live-traffic windows. The dashboard
        # slide shows the batch project, whose name is exactly PROJECT_NAME.
        for project in projects or []:
            if project.get("name") == PROJECT_NAME:
                return project["id"]
    return None


# =============================================================================
# 2. Taking a picture
# =============================================================================

class Shooter:
    """Takes pictures with one Chrome page and keeps the outcome of each."""

    def __init__(self, page):
        """Remember the page and start with an empty result list."""
        self.page = page
        self.results: dict[str, str] = {}

    def shot(self, name: str, url: str, wait_text: str | None = None, pause_ms: int = 5000,
             actions=None, full_page: bool = False, attempts: int = 3, clip=None) -> None:
        """Open `url`, wait for `wait_text` (when given) and a pause for the page to render,
        optionally run `actions(page)`, and save reports/screenshots/<name>.png (only the area
        `clip(page)` returns, when given). A page that
        fails is tried again (single-page apps often need a second load), up to `attempts`."""
        for attempt in range(1, attempts + 1):
            try:
                self.page.goto(url, wait_until="load", timeout=60_000)
                if attempt > 1:
                    self.page.reload(wait_until="load")
                if wait_text:
                    self.page.wait_for_selector(f"text={wait_text}", timeout=45_000)
                self.page.wait_for_timeout(pause_ms)
                if actions:
                    actions(self.page)
                    self.page.wait_for_timeout(1500)
                self.page.screenshot(path=str(OUT / f"{name}.png"), full_page=full_page,
                                     clip=clip(self.page) if clip else None)
                self.results[name] = "ok" if attempt == 1 else f"ok (attempt {attempt})"
                print(f"ok      {name}")
                return
            except Exception as error:   # report every failure, keep going
                self.results[name] = f"{type(error).__name__}: {str(error).splitlines()[0][:200]}"
                print(f"attempt {attempt} of {attempts} failed for {name}: {self.results[name]}")
                # What the page showed when it failed, to read the cause without another full run.
                try:
                    self.page.screenshot(path=str(OUT / f"_failed_{name}.png"))
                    (OUT / f"_failed_{name}.txt").write_text(self.page.url + "\n" + self.page.inner_text("body")[:4000])
                except Exception:
                    pass
        print(f"MISSING {name}: {self.results[name]}")
        if os.environ.get("GITHUB_ACTIONS") == "true":
            print(f"::warning title=Screenshot {name} failed::{self.results[name]}")


def show_graph(page) -> None:
    """Switch the Airflow run page from the grid to the graph with the UI's own shortcut (g),
    pressing it a second time when the graph canvas did not appear."""
    for _ in range(2):
        page.keyboard.press("g")
        page.wait_for_timeout(2500)
        if page.locator(".react-flow").count():
            return


def without_mlflow_assistant(page):
    """The screenshot area left of MLflow's assistant pane (the pane is chat, not evidence)."""
    header = page.get_by_text("MLflow Assistant").first
    size = page.viewport_size
    if header.count() and header.is_visible():
        return {"x": 0, "y": 0, "width": max(header.bounding_box()["x"] - 50, 400), "height": size["height"]}
    return None


def click_if_present(page, text: str) -> None:
    """Click the first element showing `text`; do nothing when there is none."""
    target = page.get_by_text(text, exact=True).first
    if target.count():
        target.click()


def show_tests(page, last_test: str | None) -> None:
    """Open the Tests tab of an Evidently report and, when `last_test` is given, scroll
    so that test is on screen (the recall test is the last row of a long list)."""
    click_if_present(page, "Tests")
    if last_test:
        page.wait_for_timeout(1500)
        page.get_by_text(last_test).first.scroll_into_view_if_needed()


# =============================================================================
# 3. The pictures
# =============================================================================

def show_more_columns(page) -> None:
    """Show the metric and estimator columns of the runs table through the visible "Columns"
    button and its checkbox list. A column that cannot be ticked is skipped (and printed), so
    the picture is still taken with the columns MLflow shows by default."""
    try:
        page.get_by_role("button", name="Columns").locator("visible=true").first.click(timeout=10_000)
        page.wait_for_timeout(1000)
    except Exception as error:
        print(f"columns picker not opened: {str(error).splitlines()[0][:120]}")
        return
    for name in ("val_average_precision", "trial_seconds", "estimator"):
        try:
            page.get_by_text(name, exact=True).locator("visible=true").first.click(timeout=5_000)
            page.wait_for_timeout(500)
        except Exception as error:
            print(f"column {name} not ticked: {str(error).splitlines()[0][:120]}")
    page.screenshot(path=str(OUT / "_columns_picker.png"))
    page.keyboard.press("Escape")
    page.mouse.click(1200, 700)


def capture_automl_runs(shooter: Shooter, experiment: str) -> None:
    """The MLflow runs table of one experiment: only the AutoML trials, best validation PR-AUC
    first (the parent runs would otherwise show collapsed, hiding the trials). The runs tab has
    its own route in MLflow 3; the experiment's root route shows the overview tab."""
    query = urllib.parse.urlencode({"searchFilter": "tags.kind = 'automl_trial'",
                                    "orderByKey": "metrics.`val_average_precision`", "orderByAsc": "false"})
    # Wide window: the assistant pane takes a third of the width and would hide the metric columns.
    shooter.page.set_viewport_size({"width": 2400, "height": 950})
    shooter.shot("mlflow_automl_runs", f"{MLFLOW}/#/experiments/{experiment}/runs?{query}", wait_text="trial-",
                 pause_ms=8000, actions=show_more_columns, clip=without_mlflow_assistant)
    shooter.page.set_viewport_size({"width": 1500, "height": 950})


def capture(shooter: Shooter) -> None:
    """All pictures, in the order the slides use them."""
    training_run = latest_run("phishing_training")
    validation_run = latest_run("phishing_production_validation")

    # --- Airflow ---
    if training_run:
        shooter.shot("airflow_training_graph", f"{AIRFLOW}/dags/phishing_training/runs/{training_run}",
                     wait_text="automl_v2", actions=show_graph)
    shooter.shot("airflow_training_overview", f"{AIRFLOW}/dags/phishing_training", wait_text="phishing_training")
    if validation_run:
        shooter.shot("airflow_validation_graph", f"{AIRFLOW}/dags/phishing_production_validation/runs/{validation_run}",
                     wait_text="summarize", actions=show_graph)
    shooter.shot("airflow_monitoring_overview", f"{AIRFLOW}/dags/phishing_monitoring", wait_text="phishing_monitoring")
    shooter.shot("airflow_monitoring_runs", f"{AIRFLOW}/dags/phishing_monitoring/runs", wait_text="scheduled")

    # --- MLflow ---
    experiment = mlflow_experiment_id()
    if experiment:
        capture_automl_runs(shooter, experiment)
    shooter.shot("mlflow_registry", f"{MLFLOW}/#/models/{MODEL}", wait_text=MODEL, pause_ms=6000,
                 clip=without_mlflow_assistant)
    served = get_json(f"{API}/health")
    if served:
        shooter.shot("mlflow_registry_version", f"{MLFLOW}/#/models/{MODEL}/versions/{served['registry_version']}",
                     wait_text="semver", pause_ms=6000, clip=without_mlflow_assistant)

    # --- API ---
    shooter.shot("api_docs", f"{API}/docs", wait_text="/predict",
                 actions=lambda page: click_if_present(page, "/predict"))

    # --- Evidently dashboard (UI) ---
    project = evidently_project_id()
    if project:
        shooter.shot("evidently_dashboard", f"{EVIDENTLY}/projects/{project}", pause_ms=9000, full_page=True)
        shooter.shot("evidently_reports", f"{EVIDENTLY}/projects/{project}/reports", pause_ms=6000)

    # --- Evidently per-batch HTML reports (written by the monitoring DAG) ---
    reports = ROOT / "reports" / "monitoring"
    for batch, name in (("random_values", "evidently_drift_random_values"), ("clean_test", "evidently_tests_clean"),
                        ("attacker_adaptation", "evidently_tests_attacker")):
        if (reports / f"{batch}.html").exists():
            shooter.shot(name, (reports / f"{batch}.html").as_uri(), pause_ms=4000,
                         actions=(lambda page: show_tests(page, "Recall metric" if "attacker" in name else None))
                         if "tests" in name else None)


def main() -> int:
    """Take every picture; return 1 when any is missing."""
    OUT.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel="chrome", headless=True, args=["--no-sandbox"])
        context = browser.new_context(viewport={"width": 1500, "height": 950}, device_scale_factor=2,
                                      locale="en-US", color_scheme="light")
        shooter = Shooter(context.new_page())
        capture(shooter)
        browser.close()
    (OUT / "_capture_report.json").write_text(json.dumps(shooter.results, indent=2))
    missing = [name for name, outcome in shooter.results.items() if not outcome.startswith("ok")]
    print(f"{len(shooter.results) - len(missing)} of {len(shooter.results)} pictures taken")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
