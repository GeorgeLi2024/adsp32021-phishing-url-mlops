"""Project settings in one place.

Every path, seed, data version, AutoML setting, registry rule and monitoring
threshold used by the pipeline is defined here, so a run can be reproduced (or
changed) by editing one file. Values that differ between a laptop, the Docker
stack and the CI runner (paths, service addresses, the AutoML time budget) are
read from environment variables with a default that works without any setup.
"""

import os
from pathlib import Path

# -----------------------------------------------------------------------------
# 1. Paths
# -----------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
# Everything the pipeline generates and does not commit lives under one folder.
# In the Docker stack it is the bind mount ./.runtime shared by all containers.
RUNTIME_DIR = Path(os.environ.get("PHISHING_RUNTIME_DIR", ROOT / ".runtime"))
DATA_DIR = RUNTIME_DIR / "data"
RAW_ZIP = DATA_DIR / "raw" / "phiusiil_phishing_url_dataset.zip"
DELTA_DIR = DATA_DIR / "delta"                      # versioned tables (Delta Lake)
URLS_TABLE = DELTA_DIR / "urls"                     # v0 raw base, v1 and v2 prepared
BATCHES_TABLE = DELTA_DIR / "production_batches"    # v0 clean test batch, v1 to v4 corrupted copies
MONITORING_DATA_DIR = DATA_DIR / "monitoring"
REFERENCE_FILE = MONITORING_DATA_DIR / "reference.parquet"    # validation-set baseline of the champion
LABELS_DIR = RUNTIME_DIR / "labels"                           # labels that arrive after scoring
STATE_DIR = RUNTIME_DIR / "state"                             # hand-off files between pipeline steps
LOG_DIR = RUNTIME_DIR / "logs"
PREDICTION_LOG = LOG_DIR / "predictions.jsonl"                # written by the API container
READY_DIR = LOG_DIR / "ready"                                 # <batch>.ready: batch fully sent, ready to monitor
OPERATIONAL_LOG_DIR = LOG_DIR / "operational"                 # append-time, five-minute UTC request journals
OPERATIONAL_STATE_DIR = RUNTIME_DIR / "operational"           # labels, reports and state preserved across demo runs
WORKSPACE_DIR = RUNTIME_DIR / "workspace"                     # Evidently dashboard project
REPORTS_DIR = ROOT / "reports"
MONITORING_REPORTS_DIR = REPORTS_DIR / "monitoring"
SERVING_MODEL_DIR = ROOT / "serving" / "model"                # model copied into the API image

# -----------------------------------------------------------------------------
# 2. Services (set by docker-compose.yml inside the stack)
# -----------------------------------------------------------------------------
MLFLOW_TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000")
API_URL = os.environ.get("API_URL", "http://localhost:8000")
GIT_SHA = os.environ.get("GIT_SHA", "unknown")

# -----------------------------------------------------------------------------
# 3. Data source: UCI PhiUSIIL Phishing URL dataset (id 967, CC BY 4.0)
# -----------------------------------------------------------------------------
DATA_URL = "https://archive.ics.uci.edu/static/public/967/phiusiil%2Bphishing%2Burl%2Bdataset.zip"
DATA_SHA256 = "0a639fd03aea6308c5b1c10c92aa23c2ce1505447a9137271865cd0badc9a59a"
RAW_URL_COLUMN, RAW_LABEL_COLUMN = "URL", "label"   # source label: 1 = legitimate, 0 = phishing
TARGET = "phishing"                                 # our target: 1 = phishing, 0 = legitimate

# -----------------------------------------------------------------------------
# 4. Data versions (clean base, change A, EDA, model, roll back,
#    change B, EDA, model). All versions are versions of ONE Delta table, `urls`,
#    read by ONE loader, data.load_version("urls", n).
# -----------------------------------------------------------------------------
RAW_DATA_VERSION = 0                                  # every source row, URL and label as downloaded
DATA_VERSIONS = {1: "raw URL text", 2: "scheme and www removed"}
FEATURE_VERSION = "char-tfidf-3to5-100k"              # names the TF-IDF settings below

# -----------------------------------------------------------------------------
# 5. Cleaning and splitting
# -----------------------------------------------------------------------------
MAX_URL_LENGTH = 2048       # longest URL accepted in training and by the API
SEED = 2026
# Rows are split by website (registrable domain, or IP address) so that no site
# appears in more than one split: the test set measures performance on unseen
# domains. Each group goes to a bucket 0-99 from a hash of its name.
SPLIT_BUCKETS = {"train": range(0, 70), "validation": range(70, 85), "test": range(85, 100)}
# Test isolation: model_data() keeps only these splits. Only phishing/validation.py
# may name the test split (tools/check_isolation.py enforces it).
MODEL_SPLITS = ("train", "validation")
TEST_SPLIT = "test"

# -----------------------------------------------------------------------------
# 6. Experiment tracking and AutoML
# -----------------------------------------------------------------------------
EXPERIMENT_NAME = "phishing-url-detection"
SELECTION_METRIC = "val_average_precision"   # PR-AUC on the validation split
TARGET_PRECISION = 0.99     # operating point: best recall among thresholds with precision >= 99%

# Character n-gram TF-IDF shared by every text model (fitted on training URLs only).
TFIDF_PARAMS = {"analyzer": "char", "ngram_range": (3, 5), "min_df": 2,
                "max_features": 100_000, "lowercase": False, "sublinear_tf": True,
                "dtype": "float32"}

# FLAML AutoML search, run once per data version. Estimators that accept a sparse
# TF-IDF matrix: L2 and L1 logistic regression and XGBoost. FLAML runs the first estimator
# in the list first. LightGBM also works (add "lgbm" in AUTOML_ESTIMATORS), but one trial
# took about 8 minutes on these 100,000 sparse columns, most of the time budget.
AUTOML_ESTIMATORS = os.environ.get("AUTOML_ESTIMATORS", "lrl2,lrl1,xgboost").split(",")
AUTOML_TIME_BUDGET_S = int(os.environ.get("AUTOML_TIME_BUDGET_S", "600"))   # seconds per data version
AUTOML_N_JOBS = int(os.environ.get("AUTOML_N_JOBS", "4"))
AUTOML_FIXED = {
    "task": "classification",
    "metric": "ap",              # FLAML's built-in average precision (PR-AUC)
    "eval_method": "holdout",    # the validation split is passed in; no cross-validation
    "sample": False,             # every trial trains on all training rows
    "log_type": "all",           # log every trial; FLAML's default logs only trials that beat the best so far
    "retrain_full": False,       # keep the model that was evaluated; nothing is refit on validation
    "ensemble": False,
    "seed": SEED,
}

# Baselines logged beside the AutoML trials.
BASELINES = {
    "majority_class": "predicts the training prior, reads no features",
    "url_format_rules": "logistic regression on the three URL format flags",
}

# -----------------------------------------------------------------------------
# 7. Model registry
# -----------------------------------------------------------------------------
REGISTERED_MODEL_NAME = "phishing-url-classifier"
CHAMPION_ALIAS = "champion"
# Semantic versioning rule for registered versions: MAJOR when the API input schema
# changes, MINOR for a retrained or different model, PATCH for a threshold-only change.
FIRST_SEMVER = "1.0.0"

# -----------------------------------------------------------------------------
# 8. Serving and monitoring
# -----------------------------------------------------------------------------
API_BATCH_SIZE = 500            # URLs per request when replaying a batch
MAX_URLS_PER_REQUEST = 1000
API_HEALTH_TIMEOUT_S = 5        # the health check alerts when /health is slower than this
DRIFT_SHARE_ALERT = 0.5         # alert when half the monitored columns drift (Evidently default)
DRIFT_THRESHOLD = 0.1           # normed Wasserstein distance at which a column counts as drifted
REJECTED_SHARE_ALERT = 0.01     # alert when more than 1% of inputs are rejected by the API
PERFORMANCE_TOLERANCE = 0.05    # alert when precision or recall falls 5 points below baseline
PROJECT_NAME = "Phishing URL classifier"

# Production validation scenarios, in the order they are sent. Each corrupted copy is
# made from version 0 of `production_batches` (the clean batch) and saved as the next version.
CLEAN_BATCH = "clean_test"
SCENARIOS = ["random_values", "swapped_columns", "schema_change", "attacker_adaptation"]
LABELLED_BATCHES = {CLEAN_BATCH, "attacker_adaptation"}   # labels arrive after scoring
