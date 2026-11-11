"""Project settings in one place.

Every path, seed, data version, model setting and monitoring threshold used by the
pipeline is defined here, so a run can be reproduced (or changed) from one file.
"""

from pathlib import Path

# -----------------------------------------------------------------------------
# Paths (all relative to the repository root)
# -----------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_ZIP = DATA_DIR / "raw" / "phiusiil_phishing_url_dataset.zip"
DELTA_DIR = DATA_DIR / "delta"                      # versioned tables (Delta Lake)
URLS_TABLE = DELTA_DIR / "urls"                     # v0 raw base, v1 prepared + split
BATCHES_TABLE = DELTA_DIR / "production_batches"    # v0 clean test batch, v1+ drifted copies
MONITORING_DATA_DIR = DATA_DIR / "monitoring"
REFERENCE_FILE = MONITORING_DATA_DIR / "reference.parquet"   # validation-set baseline
LABELS_DIR = MONITORING_DATA_DIR / "labels"                   # labels that arrive after scoring
PREDICTION_LOG = ROOT / "logs" / "predictions.jsonl"          # written by the API container
REPORTS_DIR = ROOT / "reports"
SERVING_MODEL_DIR = ROOT / "serving" / "model"                # model copied into the image
WORKSPACE_DIR = ROOT / "monitoring_workspace"                 # Evidently dashboard project

# -----------------------------------------------------------------------------
# Data source: UCI PhiUSIIL Phishing URL dataset (id 967, CC BY 4.0)
# -----------------------------------------------------------------------------
DATA_URL = "https://archive.ics.uci.edu/static/public/967/phiusiil%2Bphishing%2Burl%2Bdataset.zip"
DATA_SHA256 = "0a639fd03aea6308c5b1c10c92aa23c2ce1505447a9137271865cd0badc9a59a"
RAW_URL_COLUMN, RAW_LABEL_COLUMN = "URL", "label"   # source label: 1 = legitimate, 0 = phishing
TARGET = "phishing"                                 # our target: 1 = phishing, 0 = legitimate

# Data versions read by the training pipeline (Delta Lake time travel).
RAW_DATA_VERSION = 0        # clean base: the source rows exactly as downloaded
PREPARED_DATA_VERSION = 1   # deduplicated, length-checked, grouped and split

# -----------------------------------------------------------------------------
# Cleaning and splitting
# -----------------------------------------------------------------------------
MAX_URL_LENGTH = 2048       # longest URL accepted in training and by the API
SEED = 2026
# Rows are split by website (registrable domain, or IP address) so that no site
# appears in more than one split: the test set measures performance on unseen domains.
# Each group goes to a bucket 0-99 from a hash of its name.
SPLIT_BUCKETS = {"train": range(0, 70), "validation": range(70, 85), "test": range(85, 100)}

# -----------------------------------------------------------------------------
# Model selection
# -----------------------------------------------------------------------------
EXPERIMENT_NAME = "phishing-url-detection"
MLFLOW_TRACKING_URI = f"sqlite:///{ROOT / 'mlflow.db'}"
MLFLOW_ARTIFACT_DIR = ROOT / "mlartifacts"
SELECTION_METRIC = "val_average_precision"   # PR-AUC on the validation set
TARGET_PRECISION = 0.99     # operating point: highest recall with precision >= 99%

# Character n-gram TF-IDF shared by every text model (fitted on training URLs only).
TFIDF_PARAMS = {"analyzer": "char", "ngram_range": (3, 5), "min_df": 2,
                "max_features": 100_000, "lowercase": False, "sublinear_tf": True,
                "dtype": "float32"}

# Candidate algorithms compared in MLflow. "features" says what the model reads:
# nothing (prior), three URL-format flags, or the character n-gram TF-IDF matrix.
CANDIDATES = {
    "majority_class": {"features": "none", "algorithm": "DummyClassifier",
                       "params": {"strategy": "prior"}},
    "url_format_rules": {"features": "format_flags", "algorithm": "LogisticRegression",
                         "params": {"C": 1.0, "max_iter": 1000}},
    "char_tfidf_naive_bayes": {"features": "tfidf", "algorithm": "ComplementNB",
                               "params": {"alpha": 0.1}},
    "char_tfidf_sgd_log_loss": {"features": "tfidf", "algorithm": "SGDClassifier",
                                "params": {"loss": "log_loss", "alpha": 1e-6, "max_iter": 30,
                                           "tol": 1e-4, "random_state": SEED}},
    "char_tfidf_logreg_C1": {"features": "tfidf", "algorithm": "LogisticRegression",
                             "params": {"C": 1.0, "solver": "liblinear", "max_iter": 1000}},
    "char_tfidf_logreg_C10": {"features": "tfidf", "algorithm": "LogisticRegression",
                              "params": {"C": 10.0, "solver": "liblinear", "max_iter": 1000}},
}

# -----------------------------------------------------------------------------
# Model registry
# -----------------------------------------------------------------------------
REGISTERED_MODEL_NAME = "phishing-url-classifier"
CHAMPION_ALIAS = "champion"
# Semantic versioning rule for registered versions: MAJOR when the API input schema
# changes, MINOR for a retrained or different model, PATCH for a threshold-only change.
FIRST_SEMVER = "1.0.0"

# -----------------------------------------------------------------------------
# Serving and monitoring
# -----------------------------------------------------------------------------
API_URL = "http://localhost:8000"
API_BATCH_SIZE = 500            # URLs per request when replaying a batch
MAX_URLS_PER_REQUEST = 1000
DRIFT_SHARE_ALERT = 0.5         # alert when half the monitored columns drift (Evidently default)
REJECTED_SHARE_ALERT = 0.01     # alert when more than 1% of inputs are rejected by the API
PERFORMANCE_TOLERANCE = 0.05    # alert when precision or recall falls 5 points below baseline
FIRST_BATCH_DATE = "2026-11-30"  # dashboard date of the first production batch (one per day)
