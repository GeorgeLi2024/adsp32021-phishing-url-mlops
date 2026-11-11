# Phishing URL detection: an MLOps pipeline

George Li, ADSP 32021 MLOps and Inference Engineering, final project (team of one).

The model reads a raw URL and returns the probability that it is a phishing link. It
never opens the page, so a link can be scored before anyone clicks it. The project
covers the whole lifecycle: a Prefect pipeline downloads and versions the data, trains
and compares six models in MLflow, registers the best one with a semantic version,
exports it to a FastAPI service in a Docker container, and an Evidently dashboard
watches what the container receives and raises alerts when the inputs or the model's
performance change.

Results on the held-out test set (33,462 URLs from websites not seen in training),
scored through the deployed container: PR-AUC 0.9991, precision 99.14% and recall
99.64% at the threshold chosen on validation data. The monitoring raised no alert on
the clean test batch and caught all four corrupted batches (35 alerts in total).
Details are in [Results](#results).

## Repository

```
pipeline.py               Prefect flow: ingest -> version -> prepare -> train -> register -> export
production_validation.py  sends the clean and corrupted test batches to the API, then runs the monitoring
monitor.py                Prefect flow: the monitoring step on its own (can run on a schedule)
phishing/
  config.py               every path, seed, data version, model setting and alert threshold
  data.py                 download, Delta Lake versions, cleaning, website-grouped split, EDA numbers
  features.py             numeric URL features (format-rules baseline and drift monitoring)
  train.py                candidate models, metrics, MLflow tracking, model selection
  registry.py             semantic version tags, champion alias, export for serving
  monitoring.py           Evidently checks, dashboard and alerts
serving/
  app.py                  FastAPI service: GET /health, POST /predict, prediction log
  requirements.txt        packages for the Docker image
tests/test_api.py         API tests against the exported model
Dockerfile                serving image
requirements.txt          packages for the pipeline, monitoring and tests
reports/                  outputs of the runs described below (figures, tables, screenshots)
```

## Data

- Dataset: UCI PhiUSIIL Phishing URL dataset (id 967, CC BY 4.0), 235,795 labelled URLs.
  The pipeline downloads the official archive and checks its SHA-256 before using it.
- Only the `URL` and `label` columns are used. None of the dataset's precomputed
  features are used, and no URL in the dataset is ever visited.
- Target: `phishing = 1 - label` (the source codes legitimate as 1).
- Cleaning: exact duplicate URLs are dropped (keeping the first copy; no URL has
  conflicting labels) and URLs longer than 2,048 characters, the API's limit, are dropped.
- Split: every URL is assigned to a website group, its registrable domain from the
  Public Suffix List (for example `example.co.uk`), or its host when there is none
  (IP addresses). Each group goes to train, validation or test (70/15/15) by a hash of
  its name with seed 2026, so a website never appears in two splits and the test set
  measures performance on websites the model has never seen.
- The test split is not used for exploration, training, model selection or
  threshold tuning. Its labels are read for the first time in
  `production_validation.py`, after its URLs have been scored by the deployed API.

EDA (training and validation rows only, 201,900 URLs):

| | Legitimate | Phishing |
|---|---|---|
| Share of rows | 56.8% | 43.2% |
| Median URL length (characters) | 27 | 34 |
| Starts with `https://` | 100% | 48.8% |
| Host starts with `www.` | 100% | 41.2% |
| No path (`/` or empty) | 100% | 72.9% |
| All three of the above | 100% | 1.05% |

Every legitimate URL in the dataset is a bare `https://www.<domain>` home page, while
almost no phishing URL is. A model can therefore score well just by checking this
format, so the project also reports results on the URLs that have all three format
flags (the hard cases) and includes a three-flag baseline (`url_format_rules`) to
measure how much the URL text adds beyond the format. Figure:
`reports/figures/eda_format_flags.png`.

## Evaluation metric

- Model selection uses PR-AUC (average precision) for the phishing class on the
  validation split. It measures how well phishing URLs are ranked above legitimate
  ones over all thresholds and, unlike accuracy or ROC-AUC, it is not inflated by the
  many easy legitimate URLs.
- The operating point is the highest recall with precision of at least 99%. A flag
  would feed a warn or block list, so a false alarm (blocking a real website) is the
  costly error. The threshold is chosen on validation data, stored with the
  registered model, and never changed using test data.
- Also reported: ROC-AUC, precision, recall, false-positive rate and the confusion
  matrix (positive class = phishing).

## Run it locally

Requirements: Python 3.12, Docker (Docker Desktop or Colima), about 3 GB of disk.
All commands are run from the repository root.

### 1. Environment

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Training pipeline (Prefect)

```bash
python pipeline.py
```

This runs the Prefect flow `phishing-url-training-pipeline` (under four minutes on a
laptop; the first run spends about a minute downloading the data). Without a Prefect server it starts a temporary one; to keep the run history
and see it in the Prefect UI, start a server first:

```bash
prefect server start                                       # UI at http://127.0.0.1:4200
export PREFECT_API_URL=http://127.0.0.1:4200/api           # in the terminal that runs the flow
python pipeline.py
```

| Task | What it does | Output |
|---|---|---|
| `ingest` | downloads the UCI archive (first run only) and checks its SHA-256 | `data/raw/` |
| `version_raw` | saves the source rows as version 0 of the Delta table `urls` (the clean base) | `data/delta/urls` v0 |
| `prepare` | reloads v0, cleans, groups and splits it, saves version 1, computes the EDA numbers | `data/delta/urls` v1, `reports/data_preparation.json`, `reports/figures/eda_format_flags.png` |
| `train_models` | trains the six candidates on train, scores them on validation, logs each to MLflow, registers the best | `mlflow.db`, `mlartifacts/`, `reports/model_comparison.csv` |
| `register` | gives the new registry version a semantic version tag and the `champion` alias | registry tags |
| `export` | loads `models:/phishing-url-classifier@champion` and writes it for the image | `serving/model/` |

Experiment tracking UI:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000    # http://127.0.0.1:5000
```

The experiment `phishing-url-detection` has one parent run, `model-selection`, with
one nested run per candidate (parameters, validation metrics and fit time). The
parent run holds the comparison table, the confusion matrix, the monitoring baseline
and the selected model. The registered model is `phishing-url-classifier`.

### 3. Tests

```bash
pytest tests/
```

The tests load the exported model in the FastAPI app and check `/health`, that
`/predict` returns exactly the model's scores, that an over-long URL is rejected
while the rest of the request is scored, and that a request with a changed schema
is refused and logged.

### 4. Build and run the API container

```bash
docker build -t phishing-url-api:1.0.0 .
mkdir -p logs
docker run -d --name phishing-url-api -p 8000:8000 -v "$PWD/logs:/app/logs" phishing-url-api:1.0.0
```

The image holds the champion model exported in step 2; the `logs/` folder receives the
prediction log the monitoring reads. Try it:

```bash
curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" \
     -d '{"urls": ["https://www.wikipedia.org", "http://paypal.com.account-verify.example.ru/login.php"]}'
```

Interactive API docs: http://127.0.0.1:8000/docs.

API rules: `POST /predict` takes `{"urls": [...]}` with 1 to 1,000 URLs and returns,
for each URL, `phishing_probability`, `is_phishing` (probability at or above the
threshold stored with the model) and `error`. An empty URL or one over 2,048
characters is not scored (`error` says why), and the other URLs in the request are.
A body with any other field is refused with HTTP 422. Every input, scored or not, is
written to `logs/predictions.jsonl` with the batch name from the `X-Batch-Id` header.

### 5. Production validation and drift simulation

With the container running:

```bash
python production_validation.py
```

1. Baseline validation: the test split (never seen before) is sent to the API as
   batch `clean_test`. The API's scores are compared with the registered model run
   offline, the test labels are released, and the test metrics are compared with the
   validation baseline.
2. Drift simulation: four corrupted copies of the test batch are sent. Each is made
   from version 0 of the Delta table `production_batches` (the clean batch) and saved
   as the next version, so each batch can be reloaded later.

| Batch | Corruption | Kind of drift |
|---|---|---|
| `random_values` | 30% of URLs replaced by random strings of 300 to 4,000 characters | out-of-bounds values |
| `swapped_columns` | the row-id and URL columns swapped, so ids arrive as URLs | swapped feature columns |
| `schema_change` | the URL column renamed `link`, so requests carry `links` | changed schema |
| `attacker_adaptation` | phishing URLs rewritten as `https://www.<host>` with no path, the format legitimate URLs have | concept drift (labels known) |

3. Monitoring: Evidently compares each batch with the validation baseline, adds one
   snapshot per batch to the dashboard (dated one day apart from 2026-11-30), saves an
   HTML report per batch in `reports/monitoring/`, and writes every failed check to
   `reports/monitoring/alerts.json` and to the console as an `ALERT` line.

The monitoring can also run on its own over everything the API has logged:

```bash
python monitor.py
```

### 6. Monitoring dashboard

```bash
evidently ui --workspace monitoring_workspace --port 8001       # http://127.0.0.1:8001
```

Project "Phishing URL classifier". Checks on every batch, each an Evidently test whose
failure is an alert:

| Check | Data used | Alert when |
|---|---|---|
| Rejected inputs | prediction log | more than 1% of inputs rejected |
| Input drift | 10 URL features | normed Wasserstein distance of a feature at or above 0.1; half or more of the monitored columns drifting |
| Output drift | phishing score | normed Wasserstein distance at or above 0.1 |
| Precision, recall | flags joined with labels that arrive later | more than 5 points below the validation baseline |

## Data and model versions

- Data: one loader, `load_version(table, version)`, reads any version of a Delta table.
  `urls` v0 is the clean base (source rows as downloaded), v1 the prepared data; the
  pipeline always prepares v1 from v0, and a rerun checks that the saved v1 equals a
  fresh preparation. In `production_batches`, each run of `production_validation.py`
  saves the clean test batch, rolls back to it and saves each corrupted copy from it
  (on the first run: v0 clean, v1 to v4 corrupted).
- Models: MLflow numbers registry versions 1, 2, 3; each version also gets a `semver`
  tag. MAJOR changes when the API input schema changes, MINOR for a retrained or
  different model, PATCH for a threshold-only change. The first version is 1.0.0. The
  version to deploy carries the alias `champion`, and the image is built from it.
- Every setting (paths, seed, split, candidate models, TF-IDF settings, thresholds) is
  in `phishing/config.py`, and every MLflow run logs the data version it used.

## Results

All numbers below come from the runs of the commands above, saved in `reports/`.

Data preparation (`reports/data_preparation.json`): 235,795 source rows; 425 exact
duplicate URLs and 8 URLs over 2,048 characters removed; 235,362 rows in 197,706
website groups; train / validation / test = 168,178 / 33,722 / 33,462 rows; no group
in more than one split.

Model selection on the validation split (`reports/model_comparison.csv`, MLflow
experiment `phishing-url-detection`):

| Candidate | Algorithm | PR-AUC | ROC-AUC | Recall at precision >= 99% | PR-AUC, URLs with all 3 flags |
|---|---|---|---|---|---|
| char_tfidf_logreg_C10 (selected) | LogisticRegression, C=10 | 0.9987 | 0.9985 | 0.9958 | 0.666 |
| char_tfidf_sgd_log_loss | SGDClassifier, log loss | 0.9987 | 0.9985 | 0.9956 | 0.662 |
| char_tfidf_logreg_C1 | LogisticRegression, C=1 | 0.9984 | 0.9982 | 0.9943 | 0.567 |
| char_tfidf_naive_bayes | ComplementNB | 0.9936 | 0.9947 | 0.8945 | 0.510 |
| url_format_rules | LogisticRegression on 3 flags | 0.9924 | 0.9937 | 0.9874 | 0.008 |
| majority_class | DummyClassifier | 0.3952 | 0.5000 | 0 | 0.008 |

The format baseline already reaches PR-AUC 0.9924, which confirms the EDA finding. The
character n-gram models add most on the hard cases: on URLs with all three format
flags, PR-AUC goes from 0.008 to 0.666. The selected model flags a URL when its
phishing probability is at least 0.0561, the lowest validation threshold with
precision of at least 99%.

Baseline validation through the API (`reports/production_validation.json`):

| Metric (threshold 0.0561) | Validation | Test, through the API |
|---|---|---|
| PR-AUC | 0.9987 | 0.9991 |
| ROC-AUC | 0.9985 | 0.9989 |
| Precision | 99.19% | 99.14% |
| Recall | 99.58% | 99.64% |
| False-positive rate | 0.53% | 0.56% |
| Confusion matrix (TN, FP, FN, TP) | 20,285, 109, 56, 13,272 | 20,153, 114, 47, 13,148 |
| PR-AUC, URLs with all 3 flags | 0.666 | 0.696 |

The API's scores equal the registered model's scores computed offline (largest
difference 1.7e-18, same flag on all 33,462 URLs).

Monitoring (`reports/monitoring/monitoring_summary.csv` and `alerts.json`):

| Batch | Inputs | Rejected | Drifted columns | Score drift | Precision | Recall | Alerts |
|---|---|---|---|---|---|---|---|
| clean_test | 33,462 | 0% | 0 of 11 | 0.002 | 99.1% | 99.6% | 0 |
| random_values | 33,462 | 15.5% | 10 of 11 | 0.215 | - | - | 12 |
| swapped_columns | 33,462 | 0% | 10 of 11 | 1.239 | - | - | 11 |
| schema_change | 33,462 | 100% | - | - | - | - | 1 |
| attacker_adaptation | 31,447 | 0% | 9 of 11 | 0.645 | 97.8% | 44.8% | 11 |

- Random values: the API rejects the 5,174 random strings over 2,048 characters, and
  the rest shift every length and character-count feature.
- Swapped columns: numeric ids arrive as URLs; nothing is rejected, but the URL
  features and the score drift.
- Schema change: every request is refused with HTTP 422, so no prediction is made;
  only the rejected-share check can see this, and it fires at 100%.
- Attacker adaptation: phishing URLs that copy the legitimate format are still
  accepted and look normal one by one, but the format flags and the score drift
  before any label arrives, and once labels arrive recall falls from 99.6% to 44.8%
  and the recall check fails.

## Reproducibility

- Package versions are pinned in `requirements.txt` and `serving/requirements.txt`.
- The dataset is checked against its SHA-256; the split depends only on a hash of each
  website group and seed 2026; SGD uses the same seed; the drift batches use a seeded
  random generator. Rerunning the commands above gives the same split, models,
  threshold and metrics.
- Generated files (`data/`, `mlflow.db`, `mlartifacts/`, `serving/model/`, `logs/`,
  `monitoring_workspace/`) are not in the repository; the commands rebuild them.

## Limits

- Every legitimate URL in this dataset is a home page, so the test numbers are higher
  than they would be on real traffic; the attacker-adaptation batch shows the effect.
  The next step is adding newer labelled URLs with paths, then retraining (a MINOR
  version under the rule above).
- The dataset has no timestamps, so the dashboard dates are one day per batch; real
  performance monitoring needs labels that arrive after scoring, as the labelled
  batches do here.

## Data source

Prasad, A. and Chandra, S. (2024). PhiUSIIL: A diverse security profile empowered
phishing URL detection framework based on similarity index and incremental learning.
Computers & Security, 136, 103545. Dataset: UCI Machine Learning Repository, id 967,
https://archive.ics.uci.edu/dataset/967 (CC BY 4.0).
