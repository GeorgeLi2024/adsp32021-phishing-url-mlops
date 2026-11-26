# Phishing URL detection: an MLOps pipeline

[![MLOps pipeline](https://github.com/GeorgeLi2024/adsp32021-phishing-url-mlops/actions/workflows/mlops-pipeline.yml/badge.svg)](https://github.com/GeorgeLi2024/adsp32021-phishing-url-mlops/actions/workflows/mlops-pipeline.yml)

George Li, ADSP 32021 MLOps and Inference Engineering, final project (team of one).

The model reads a raw URL and returns the probability that it is a phishing link. It
never opens the page, so a link can be scored before anyone clicks it. The project covers
the whole lifecycle, and all of it runs from one `docker-compose.yml` and one script:

1. **Airflow** downloads and versions the data (Delta Lake), prepares it two ways, and runs
   a **FLAML AutoML** search on each version.
2. **MLflow** tracks every trial (hyperparameters and metrics) and each search's log and
   figures, and holds the model registry; the winner is registered with a semantic version and the alias `champion`.
3. The champion is exported into a **Docker** image that serves it with **FastAPI**.
4. A second Airflow DAG sends the held-out test set, then four corrupted copies of it, to
   the deployed API. A third DAG, scheduled every five minutes, watches the API's inputs
   and outputs with **Evidently**, shows them on a dashboard, and turns failed checks into
   alerts.
5. **GitHub Actions** runs the same script on a clean machine and keeps the results.

<!-- generated:headline start -->
The champion model is registry version 1 (v1.0.0, lrl2 on data version 1). Scored through the deployed container, the held-out test set (33,462 URLs from websites not seen in training) gets PR-AUC 0.9991, precision 99.04% and recall 99.67% at the threshold chosen on validation data. The monitoring raised 0 alerts on the clean test batch and 35 on the four corrupted batches, each of which raised at least one. Numbers from https://github.com/GeorgeLi2024/adsp32021-phishing-url-mlops/actions/runs/45861775227.
<!-- generated:headline end -->

Details are in [Results](#results). Where each piece of evidence lives is in
[Evidence map](#evidence-map).

## Architecture

```mermaid
flowchart TB
    subgraph STACK["docker compose stack (GitHub Actions runner or your machine)"]
        direction TB
        subgraph TRAIN["Training path: Airflow DAG phishing_training"]
            direction LR
            UCI[("UCI PhiUSIIL archive<br/>SHA-256 checked")] --> V0["Delta table urls<br/>v0 clean base"]
            V0 --> V1["urls v1<br/>raw URL text"]
            V1 --> AUTO1["EDA v1 + FLAML AutoML<br/>lrl2, lrl1, xgboost"]
            V0 -. "roll back to v0" .-> V2["urls v2<br/>scheme and www removed"]
            V2 --> AUTO2["EDA v2 + FLAML AutoML"]
            AUTO1 --> MLF[("MLflow server<br/>Postgres + artifacts<br/>every trial tracked")]
            AUTO2 --> MLF
            MLF --> REG["Model registry<br/>semver tags, alias champion"]
        end
        subgraph DEPLOY["Deployment and monitoring path"]
            direction LR
            EXP["Export champion<br/>serving/model"] --> IMG["Docker image<br/>phishing-url-api:semver"]
            IMG --> API["FastAPI container<br/>POST /predict, GET /health"]
            VAL["Airflow DAG<br/>phishing_production_validation<br/>clean + 4 corrupted batches"] --> API
            API --> LOG[("prediction log")]
            LOG --> MON["Airflow DAG phishing_monitoring<br/>every 5 min + after each batch"]
            MON --> EVD["Evidently dashboard<br/>snapshots and tests"]
            MON --> ALERT["Alerts: red Airflow run,<br/>alerts.json, CI annotations"]
        end
        REG --> EXP
    end
    GH["GitHub Actions<br/>mlops-pipeline.yml<br/>run_all.sh"] --> STACK
```

The same diagram is `docs/architecture.mmd`; the workflow renders it to
`reports/figures/architecture.png`.

## Stack

| Tool | Version | Course week | Role here |
|---|---|---|---|
| Apache Airflow | 3.4.0 (LocalExecutor, Postgres) | 3 (Session 3 Airflow exercise) | three DAGs: training, production validation, scheduled monitoring |
| FLAML AutoML | 2.8.0 | 4 (Assignment 3) | searches L2 and L1 logistic regression and XGBoost per data version (LightGBM can be added) |
| MLflow | 3.18.0 (tracking server, Postgres store) | 3 | experiment tracking, artifacts, model registry |
| Delta Lake (`deltalake`) | 1.6.6 | 2 (Assignment 1) | data versions of the `urls` table and of the production batches |
| Docker, FastAPI | python:3.12-slim, FastAPI 0.150.0 | 8 | the model service |
| Evidently | 0.7.23 | 8 (Assignment 4) | drift and performance checks, dashboard |
| GitHub Actions | ubuntu-latest runner | 1 (CI/CD) | runs the whole pipeline on a clean machine |
| scikit-learn, LightGBM, XGBoost | 1.9.1, 4.7.0, 2.1.4 | 4 | TF-IDF features and the estimators FLAML can search |

Airflow keeps its own pinned packages (Airflow's constraint file, for example pandas 3).
The pipeline's packages (`requirements.txt`) are installed in a second Python environment
inside the Airflow image, `/opt/ml-venv`, and each Airflow task runs one pipeline step
there (`python -m phishing.steps <step>`). So the two sets of pins never have to agree.

## Data, metric and split

- **Dataset:** UCI PhiUSIIL Phishing URL dataset (id 967, CC BY 4.0), 235,795 labelled URLs.
  The pipeline downloads the official archive and checks its SHA-256 before using it. Only
  the `URL` and `label` columns are used; none of the dataset's precomputed features, and no
  URL is ever visited.
- **Target:** `phishing = 1 - label` (the source codes legitimate as 1).
- **Cleaning:** exact duplicate URLs are dropped (the first copy is kept; no URL has
  conflicting labels) and URLs longer than 2,048 characters, the API's limit, are dropped.
- **Split:** every URL belongs to a website group, its registrable domain from the Public
  Suffix List (for example `example.co.uk`), or its host when there is none (IP addresses).
  Each group goes to train, validation or test (70/15/15) by a hash of its name with seed
  2026, so a website never appears in two splits and the test set measures performance on
  websites the model has never seen.
- **Test isolation, and how the code enforces it.** The test rows are stored in the table
  like the others, but `data.model_data()` keeps only training and validation rows
  (`config.MODEL_SPLITS`), and EDA, AutoML, model selection and the threshold all work on
  its output. Among the pipeline's source files, the name of the test split appears only in
  `phishing/config.py` (where it is defined) and `phishing/validation.py`, which first selects the test rows when the
  production validation DAG sends them to the deployed API and then releases their labels.
  Cleaning and the split assignment (`data.prepare`) run over every row once, because each
  row has to be assigned a split; no fit, tuning, model selection or threshold uses a test
  row. `tools/check_isolation.py` parses every Python file under `phishing/`, `dags/`,
  `serving/` and `scripts/`, and the screenshot and MLflow export tools, and fails CI if any
  of them other than those two names the test split.
- **EDA finding.** Every legitimate URL in the dataset is a bare `https://www.<domain>` home
  page, while about 1% of phishing URLs are. A model can score well just by checking that
  format. So the project (a) reports results on the URLs that have all three format flags
  (the hard cases), (b) logs a three-flag baseline, and (c) trains a second model on text
  with the scheme and `www.` removed (data version 2).

### Evaluation metric

- **Model selection: PR-AUC** (average precision) of the phishing class on the validation
  split. It measures how well phishing URLs are ranked above legitimate ones over all
  thresholds. Legitimate URLs scored below every phishing URL leave it unchanged, while they
  raise ROC-AUC.
- **Operating point:** a flag would feed a warn or block list, so a false alarm (blocking a
  real website) is the costly error. Among all score thresholds whose validation precision
  is at least 99%, the rule takes those with the best recall and, of those, the highest one
  (the fewest false alarms for the same phishing caught). The threshold is chosen on
  validation data, stored with the registered model, and never changed using test data.
- Also reported: ROC-AUC, precision, recall, F1, false-positive rate, the confusion matrix
  (phishing positive), and PR-AUC on the hard subgroup.
- **Baselines** logged beside the AutoML trials: `majority_class` (predicts the training
  prior) and `url_format_rules` (logistic regression on the three format flags).
- **Champion against the three-flag baseline.** On validation data the three-flag rule has no
  false alarms, because every legitimate URL in this dataset has all three flags, while the
  champion has some false alarms and catches more phishing URLs (the counts are in Results). So
  what the champion adds is recall, not precision, and the rule's perfect precision is a property
  of this dataset that real traffic would not share (see the EDA finding and data version 2).

### AutoML search

FLAML searches estimators and hyperparameters for each data version within a time budget,
600 seconds and 4 threads by default (`AUTOML_TIME_BUDGET_S`, `AUTOML_N_JOBS`); the workflow uses
300 seconds and 2 threads on a private repository's 2-core runner, as in the reported run. The estimators are L2 and L1
logistic regression and XGBoost (`AUTOML_ESTIMATORS`); FLAML runs the first one listed, `lrl2`,
first and then decides itself how many trials each estimator gets. Every trial is logged and
tracked in MLflow, and the Trials column of the model comparison table in Results shows how many
each estimator got in the reported run. A search can end a little before or after its budget;
the Search time column is the real time. LightGBM works
too, but it is not in the default list: in an earlier run one LightGBM trial took about 8 minutes
on the 100,000 sparse columns, most of the budget.

### Data versions

The sequence: load the data, register a clean base version, change
the data, EDA, model, roll back to the base, change the data differently, EDA, model,
results. One Delta table (`urls`), one loader (`load_version`), one variable name.

| Version of `urls` | Made from | Change | Used by |
|---|---|---|---|
| v0 | the downloaded CSV | none: the clean base | everything below |
| v1 | v0 | deduplicate, length filter, website groups and split; model text = the raw URL | EDA v1, AutoML v1 |
| (roll back) | `load_version("urls", 0)` | | |
| v2 | v0 | same cleaning and split; model text = the URL without scheme, leading `www.` and trailing `/` | EDA v2, AutoML v2 |
| `production_batches` v0 | the test rows of the champion's data version | the clean test batch | baseline validation |
| `production_batches` v1 to v4 | roll back to v0 each time | one corruption each | drift simulation |

`phishing/config.py` names the data versions, the TF-IDF settings and the AutoML settings in
one place. Every MLflow run logs its data version, and each data version's parent run also logs
the feature version and settings hash.

## Run it locally

**You need:** Docker with Compose v2 (Docker Desktop, or Docker Engine on Linux; Windows via
WSL 2), a Docker engine with 8 GB of memory or more (16 GB is comfortable), about 15 GB of
free disk, `bash`, `curl`, `tar`, `gzip` and Python 3.10 or newer (standard library only, used by
`scripts/dagctl.py`). Nothing else is installed on your machine; everything else is in the
images.

```bash
git clone https://github.com/GeorgeLi2024/adsp32021-phishing-url-mlops.git
cd adsp32021-phishing-url-mlops
./scripts/run_all.sh
```

That is the whole pipeline, and it is exactly what the GitHub Actions workflow runs. The
AutoML time budget and the CPU threads are set in `.env`, which is created from `.env.example` on
the first run (600 seconds and 4 threads). The reported results come from a GitHub-hosted 2-core
runner with a 300 second budget and 2 threads, where `run_all.sh` took about 28 minutes and the
whole job about 34; to repeat those settings, set `AUTOML_TIME_BUDGET_S=300` and
`AUTOML_N_JOBS=2` in `.env`. The script first clears `reports/`, so a local run replaces the
committed results (`git restore reports` brings them back; the screenshots and the architecture
image come from the CI workflow, not from `run_all.sh`). When it ends, the stack is still running:

| What | Address |
|---|---|
| Airflow (no login on localhost) | http://localhost:8080 |
| MLflow tracking and registry | http://localhost:5001 (set `MLFLOW_PORT` to change it) |
| API interactive docs | http://localhost:8000/docs |
| Evidently dashboard | http://localhost:8001 |

Stop it with `docker compose --profile serve down -v`, or remove it together with every
generated file with `./scripts/clean.sh`.

### What `run_all.sh` does, step by step, with expected output and time

| Step | Command it runs | Expected result | Time in the reported run (2-core runner, 300 s budget) |
|---|---|---|---|
| 1 | `docker compose build`, `docker compose up -d ...`, `dagctl.py wait-stack` | Postgres, MLflow, Airflow up; the three DAGs registered | 7 min |
| 2 | `dagctl.py run phishing_training` | ten tasks green; `serving/model/model_info.json`; reports | 13 min |
| 3 | `docker compose --profile serve build/up api evidently-ui` | `http://localhost:8000/health` answers with the champion's semver | steps 3 to 5 together: 3 min |
| 4 | `dagctl.py wait-scheduled phishing_monitoring --unpause` | a fresh successful scheduled run before any test traffic. A fresh failure stops the pipeline | (in the 3 min above) |
| 5 | `pytest tests/test_live_api.py` inside the stack, `scripts/api_demo.sh` | 7 tests pass; `reports/api_demo.txt`. The refused test requests make the scheduled run that checks their window red | (in the 3 min above) |
| 6 | `dagctl.py run phishing_production_validation` | all tasks green; the monitoring runs for the four corrupted batches are red | 5 min |
| 7 | `tools/export_mlflow.py`, `pg_dump`, artifact tarball | `reports/mlflow_runs.csv`, `.runtime/export/*` | under 1 min |
| 8 | `tools/check_alerts.py` | `PASS` on all five batches; exit status 0 | seconds |

The Airflow tasks, in order:

| DAG | Tasks | Writes |
|---|---|---|
| `phishing_training` | `ingest` > `version_raw` > `prepare_v1` > `eda_v1` > `automl_v1` > `rollback_and_prepare_v2` > `eda_v2` > `automl_v2` > `register` > `export` | Delta `urls` v0 to v2, MLflow runs and registry, `reports/data_preparation.json`, `model_comparison.csv`, `automl_summary.json`, `automl_trials.csv`, `training_summary.json`, figures, `serving/model/` |
| `phishing_production_validation` | `reset_state` > `prepare_clean_batch` > `send_clean_test` > `release_labels_clean_test` > `compare_with_baseline` > `monitor_clean_test` > for each corruption `make_`, `send_`, (`release_labels_`), `monitor_` > `summarize` | Delta `production_batches` v0 to v4, the prediction log, `reports/production_validation.json` |
| `phishing_monitoring` (every 5 minutes, and after each batch) | `check_api_health` > `find_new_batches` > `run_checks` > `raise_alerts` | Evidently snapshots, `reports/monitoring/monitoring_summary.csv`, `alerts.json`, one HTML report per batch (CI artifact only) |

### Running one piece by hand

Open Airflow at http://localhost:8080, unpause a DAG and press the trigger button, or run
one step in the pipeline environment:

```bash
docker compose exec airflow-scheduler bash -c "cd /opt/project && /opt/ml-venv/bin/python -m phishing.steps eda_v1"
```

The unit tests need Python 3.12 and `pip install -r requirements-dev.txt`:

```bash
python -m pytest tests/unit tests/smoke        # pure logic, a tiny AutoML run, the API contract
python tools/check_docstrings.py && python tools/check_isolation.py
```

## The API

`POST /predict` takes `{"urls": ["https://...", ...]}` with 1 to 1,000 URLs and returns, for
each URL, `phishing_probability`, `is_phishing` (probability at or above the threshold stored
with the model) and `error`. An empty URL or one over 2,048 characters is not scored (`error`
says why) and the other URLs in the request are. A body with any other field is refused with
HTTP 422. `GET /health` reports the registered model, registry version, semantic version,
data version and threshold. Each returned prediction includes a server-generated
`prediction_id`, which also appears in the logs. The demo log preserves the `X-Batch-Id`
header and, for a request that reached the model, the time it took. The operational journal records every request, including
requests without that header. A refused request is logged as one record with the number of
inputs it carried.

```bash
curl http://localhost:8000/health
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" \
     -d '{"urls": ["https://www.wikipedia.org", "http://paypal.com.account-verify.example.ru/login.php"]}'
```

## Monitoring and alerts

Every five minutes, the `phishing_monitoring` DAG reads closed UTC windows from
`.runtime/logs/operational/` and compares the requests with the champion's validation
baseline. A request belongs to the window in which it was written to the journal. This
includes requests sent by the validation runner when it uses the API. The named validation
batches still run their own checks through their readiness markers. `run_all.sh` requires a
fresh successful scheduled run before it sends any test traffic; the live API tests then send
refused requests on purpose, so the scheduled run that checks their window is red.

The Evidently workspace carries a separate **Phishing URL classifier live traffic**
project. Each closed window gets its drift and service snapshot first. To check performance,
an operator supplies independently verified labels in
`.runtime/operational/labels/<window>.parquet` with columns `prediction_id` and
`phishing` (0 for legitimate, 1 for phishing). Prepare the file outside the watched folder
and move it into place once written. Use the IDs returned by the API or recorded in the
window log. Performance runs once all scored predictions have labels, even when their
labels arrive after drift was checked. Schema and input refusals count toward service health.
Operational reports and alert records live in `.runtime/operational/reports/` and persist
across validation resets.

| Check | Data | Alert when |
|---|---|---|
| API health | `/health` | not 200 within 5 seconds (the task fails) |
| Rejected inputs | prediction log | more than 1% of a batch rejected |
| Input drift | 10 URL features | normed Wasserstein distance of a feature at or above 0.1; half or more of the monitored columns drifting |
| Output drift | phishing score | normed Wasserstein distance at or above 0.1 |
| Performance | flags joined with labels that arrive later | precision or recall more than 5 points below the validation baseline |

An alert reaches three places: (1) the last task of the run, `raise_alerts`, fails, so the
run is red in the Airflow grid; (2) a line `ALERT [batch] check: description` is printed in
the task log and the alert is written to the corresponding demo or operational
`alerts.json`; (3)
`tools/check_alerts.py`, the last step of `run_all.sh`, asserts the designed pattern and
fails the run otherwise (in GitHub Actions it also prints one `::notice` line per alert, of which GitHub shows at
most 10 as annotations, and a table in the job summary).

**The anomaly verification** sends four corrupted copies of the clean test batch:

| Batch | Corruption | Kind | Must be caught by |
|---|---|---|---|
| `random_values` | 30% of URLs replaced by random strings of 300 to 4,000 characters | out-of-bounds values | any check |
| `swapped_columns` | the row-id and URL columns swapped, so ids arrive as URLs | swapped feature columns | any check |
| `schema_change` | the URL field renamed, so requests carry `links` | changed schema | the rejected-share check (every request is refused with 422) |
| `attacker_adaptation` | phishing URLs rewritten as `https://www.<host>` with no path | concept drift (labels known) | any check; the recall it reaches is measured and printed, not required to fall |

`tools/check_alerts.py` fails unless the clean batch raises zero alerts and every corrupted
batch raises at least one (and the schema change is caught by the rejected-share check).

## Model versions

MLflow numbers registry versions 1, 2, 3. Each version also gets a **semantic version** tag:
MAJOR when the API input schema changes, MINOR for a retrained or different model, PATCH for
a threshold-only change (`phishing/semver.py`). The first run registers the data version 1
winner as 1.0.0 and the data version 2 winner as 1.1.0. The **champion rule**, fixed before
any run: the version with the higher validation PR-AUC gets the alias `champion` (a tie goes
to the lower data version). The Docker image is tagged with the champion's semantic version,
`/health` returns it, and the tags on the registry version hold the data version, feature
version, estimator, threshold, validation scores, settings hash and git commit.

## The same run in CI

`.github/workflows/mlops-pipeline.yml` has two jobs:

- **checks** (about 3 minutes): installs the pinned packages and runs `pip check`, the
  docstring and test-isolation checks, the unit tests, a smoke test that runs the real FLAML
  call and an MLflow round trip on 600 synthetic URLs, the API contract tests, a parse of the
  three DAGs with Airflow 3.4.0 itself, and `docker compose config`.
- **pipeline** (about 34 minutes on the 2-core runner): `./scripts/run_all.sh` on the runner, then Playwright
  screenshots of the Airflow, MLflow, API docs and Evidently pages, the architecture diagram
  rendered from Mermaid, logs and image digests, and the slide deck built from the run's own
  files. Everything is uploaded as the artifact `evidence-<run number>`.

Download an artifact with `gh run download <run id> -n evidence-<run number>`.

## Evidence map

| Spec point | Where to look |
|---|---|
| Dataset, target, checksum | `reports/data_preparation.json`; the `ingest` task log |
| Evaluation metric and justification | this README; `reports/training_summary.json` |
| Train/test split, test isolation | `reports/data_preparation.json` ("groups_in_more_than_one_split": 0); `tools/check_isolation.py`; task order of `phishing_production_validation` |
| Orchestrator, automated preprocessing and training | Airflow DAG `phishing_training`: `screenshots/airflow_training_graph.png`, `airflow_runs.json` |
| AutoML, hyperparameters, metrics, artifacts in MLflow | `reports/mlflow_runs.csv`, `automl_trials.csv`, `automl_summary.json`, `mlflow_artifacts.txt`, `screenshots/mlflow_automl_runs.png`; the full database dump in the artifact's `.runtime/export/` |
| Model registry, semantic versions | `reports/mlflow_registry.json`, `screenshots/mlflow_registry.png`, `mlflow_registry_version.png` |
| Containerized deployment, real-time predictions | `Dockerfile`, `reports/api_demo.txt`, `screenshots/api_docs.png`, the `tests/test_live_api.py` output in the log |
| Monitoring dashboard | `screenshots/evidently_dashboard.png` |
| Baseline validation | `reports/production_validation.json` (`api_vs_offline`, `validation_baseline`, `test`), `figures/test_confusion_matrix.png` |
| Drift simulation and anomaly verification | `reports/monitoring/` (`monitoring_summary.csv`, `alerts.json`, `alert_check.txt`; the HTML report per batch is in the CI artifact only), `screenshots/airflow_monitoring_runs.png`, `evidently_drift_random_values.png`, `evidently_tests_attacker.png` |
| Reproducibility | `logs/versions.txt` (image digests) and `logs/pip-freeze-*.txt` (both in the CI artifact), the workflow run |

## Repository

```
README.md                    this file
docker-compose.yml           the whole stack, used by CI and locally
.env.example                 AutoML time budget and CPU threads
Dockerfile                   API image (FastAPI + the exported champion)
requirements.txt             pipeline packages, pinned (installed in /opt/ml-venv in the Airflow image)
requirements-dev.txt         adds what the tests, screenshots and slides need
docker/                      Airflow, MLflow and Evidently images, Postgres init script
dags/                        three thin Airflow DAG files; each task runs one pipeline step
phishing/                    the pipeline package
  config.py                  every path, seed, data version, AutoML setting, threshold
  data.py                    download, Delta versions, cleaning, split, EDA
  features.py                URL features, text normalization of data version 2
  metrics.py                 PR-AUC, the operating-point rule, confusion-matrix metrics
  train.py                   baselines, the servable pipeline, the champion rule
  automl.py, trials.py       FLAML search, MLflow logging of every trial
  registry.py, semver.py     semantic versions, champion alias, export for serving
  corruptions.py             the four drift corruptions
  validation.py              sending batches, label release, baseline comparison
  monitoring.py              Evidently checks, dashboard, alerts
  steps.py                   command-line entry point used by every Airflow task
serving/                     FastAPI app and its requirements
scripts/                     run_all.sh (the one entry point), dagctl.py, api_demo.sh, clean.sh
tools/                       check_alerts, check_isolation, check_docstrings, check_dags,
                             capture_screenshots, export_mlflow, build_slides, update_readme
tests/                       unit/ (pure logic), smoke/ (CI), test_live_api.py (running stack)
docs/architecture.mmd        the architecture diagram source
reports/                     outputs of the committed CI run
.github/workflows/           the CI workflow
```

## Results

All numbers below are written from the files in `reports/` by `tools/update_readme.py`.

<!-- generated:results start -->
**Data preparation** (`reports/data_preparation.json`): 235,795 source rows; 425 exact duplicate URLs and 8 URLs over 2,048 characters removed; 235,362 rows in 197,706 website groups; train / validation / test = 168,178 / 33,722 / 33,462 rows; 0 groups in more than one split.

**AutoML per data version** (`reports/automl_summary.json`, MLflow experiment `phishing-url-detection`):

| Data version | Winner | Trials | Search time | PR-AUC | ROC-AUC | Recall at precision >= 99% | PR-AUC, URLs with all 3 flags |
|---|---|---|---|---|---|---|---|
| 1: raw URL text | lrl2 | 46 | 299 s (budget 300 s) | 0.9988 | 0.9986 | 99.55% | 0.656 |
| 2: scheme and www removed | lrl2 | 33 | 300 s (budget 300 s) | 0.9285 | 0.9316 | 64.73% | 0.446 |

**Champion against the three-flag rule** (validation split): the rule has 0 false alarms and recall 98.74% (PR-AUC 0.9924); the champion has 133 false alarms and recall 99.55% (PR-AUC 0.9988). It catches 108 more phishing URLs and raises 133 more false alarms.

**Model comparison** (`reports/model_comparison.csv`; AutoML rows are the best trial of each estimator):

| Data version | Candidate | Kind | Validation PR-AUC | Trials |
|---|---|---|---|---|
| 1 | majority_class | baseline | 0.3952 | - |
| 1 | url_format_rules | baseline | 0.9924 | - |
| 1 | automl_lrl1 | automl_best_trial | 0.9987 | 3 |
| 1 | automl_lrl2 | automl_best_trial | 0.9988 | 38 |
| 1 | automl_xgboost | automl_best_trial | 0.9952 | 5 |
| 2 | majority_class | baseline | 0.3952 | - |
| 2 | url_format_rules | baseline | 0.9924 | - |
| 2 | automl_lrl1 | automl_best_trial | 0.9262 | 1 |
| 2 | automl_lrl2 | automl_best_trial | 0.9285 | 28 |
| 2 | automl_xgboost | automl_best_trial | 0.7869 | 4 |

**Baseline validation through the API** (`reports/production_validation.json`, threshold 0.0203):

| Metric | Validation | Test, through the API |
|---|---|---|
| PR-AUC | 0.9988 | 0.9991 |
| ROC-AUC | 0.9986 | 0.9990 |
| Precision | 99.01% | 99.04% |
| Recall | 99.55% | 99.67% |
| False-positive rate | 0.65% | 0.63% |
| Confusion matrix (TN, FP, FN, TP) | 20,261, 133, 60, 13,268 | 20,139, 128, 44, 13,151 |

The API's scores equal the registered model's scores computed offline (largest difference 0.0e+00, same flag on 33,462 of 33,462 URLs).

**Monitoring** (`reports/monitoring/monitoring_summary.csv` and `alerts.json`):

| Batch | Inputs | Rejected | Drifted columns | Score drift | Precision | Recall | Alerts |
|---|---|---|---|---|---|---|---|
| clean_test | 33,462 | 0.00% | 0 of 11 | 0.002 | 99.04% | 99.67% | 0 |
| random_values | 33,462 | 15.46% | 10 of 11 | 0.216 | - | - | 12 |
| swapped_columns | 33,462 | 0.00% | 10 of 11 | 1.243 | - | - | 11 |
| schema_change | 33,462 | 100.00% | - | - | - | - | 1 |
| attacker_adaptation | 31,447 | 0.00% | 9 of 11 | 0.664 | 96.60% | 32.48% | 11 |
<!-- generated:results end -->

## Reproducibility and limits

- Package versions are pinned in `requirements.txt`, `serving/requirements.txt` and the
  Dockerfiles; the CI artifact lists the image digests and the `pip freeze` of both images.
- The dataset is checked against its SHA-256; the split depends only on a hash of each
  website group and seed 2026; FLAML, the corruptions and the baselines use seed 2026.
  Rerunning gives the same data versions, splits, baseline models and corruptions; the chosen
  model, its threshold, the monitoring reference built from its validation scores and the exact
  alert counts can differ, the threshold most, because even a refit of
  the same configuration on another machine gives slightly different weights. The numbers in
  `reports/` and on the slides all come from one CI run.
- **AutoML tolerance.** FLAML picks estimators partly by measured trial time, so a rerun on
  another machine can choose a slightly different configuration. AutoML metrics are
  comparable but not identical; the registered model, its exact configuration and the
  MLflow run id are the record of what was deployed. Exact replay of the chosen
  configuration is not built.
- Every legitimate URL in this dataset is a home page, so the test numbers need not carry
  over to real traffic; the attacker-adaptation batch shows one way they can fail. The next
  step is newer labelled URLs with paths, then retraining (a MINOR version).
- The dataset has no timestamps, so drift over time is simulated with batches, and the
  dashboard shows the real time each batch was checked.
- The local login is switched off for the demo stack (Airflow's documented local-only
  setting) and MLflow accepts the host names of the compose network; do not expose the
  published ports to a network you do not trust.

## Data source

Prasad, A. and Chandra, S. (2024). PhiUSIIL: A diverse security profile empowered phishing
URL detection framework based on similarity index and incremental learning. Computers &
Security, 136, 103545. Dataset: UCI Machine Learning Repository, id 967,
https://archive.ics.uci.edu/dataset/967 (CC BY 4.0).

## Software

Built with Apache Airflow, MLflow, FLAML, Evidently, FastAPI, Docker Compose and Delta Lake for
Python (delta-rs). The versions are pinned in `requirements.txt`, `serving/requirements.txt` and
the Docker files.
