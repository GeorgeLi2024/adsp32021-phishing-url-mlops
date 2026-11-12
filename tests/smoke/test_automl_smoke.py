"""The AutoML and MLflow code paths on a tiny synthetic URL set (runs in CI, ~1 minute).

The real pipeline spends 25 minutes in the training DAG before it reaches these code paths.
This test runs the same FLAML call (same settings from config.py), the same estimator
families, the trial logging, the servable pipeline and the MLflow model round trip on 600
synthetic URLs, so a package incompatibility fails the fast checks job, not the long one.
MLflow writes to a temporary SQLite database, not to the tracking server.
"""

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pytest
from flaml import AutoML
from lightgbm import LGBMClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

from phishing import automl, config, train
from phishing.features import normalize_urls
from phishing.metrics import phishing_scores
from phishing.trials import best_trial, read_flaml_log


def synthetic_urls(n=600):
    """Half legitimate (https://www.<word>.com) and half phishing-looking URLs, with labels."""
    rng = np.random.default_rng(0)
    words = ["alpha", "bravo", "delta", "echo", "lima", "oscar", "papa", "tango", "union", "victor"]
    urls, labels = [], []
    for i in range(n):
        word = words[rng.integers(len(words))]
        if i % 2 == 0:
            urls.append(f"https://www.{word}{i}.com")
            labels.append(0)
        else:
            urls.append(f"http://{word}-secure-login{i}.example.ru/verify/{rng.integers(10**6)}.php")
            labels.append(1)
    return np.array(urls, dtype=object), np.array(labels)


@pytest.fixture(scope="module")
def features():
    """TF-IDF features for the synthetic URLs: train/validation matrices and the fitted vectorizer."""
    urls, labels = synthetic_urls()
    texts = normalize_urls(urls)
    vectorizer = TfidfVectorizer(**{**config.TFIDF_PARAMS, "max_features": 2000})
    x_train = vectorizer.fit_transform(texts[:400])
    x_val = vectorizer.transform(texts[400:])
    return urls, labels, vectorizer, x_train, x_val


def test_every_estimator_family_fits_a_sparse_tfidf_matrix(features):
    """LightGBM, XGBoost and L1/L2 logistic regression all accept the sparse matrix and give probabilities."""
    _, labels, _, x_train, x_val = features
    for model in (LGBMClassifier(n_estimators=5, verbose=-1), XGBClassifier(n_estimators=5),
                  LogisticRegression(solver="saga", max_iter=200),
                  LogisticRegression(l1_ratio=1.0, solver="saga", max_iter=200, C=1.0)):
        model.fit(x_train, labels[:400])
        probabilities = model.predict_proba(x_val)
        assert probabilities.shape == (200, 2)


def test_flaml_search_trials_pipeline_and_mlflow_round_trip(features, tmp_path):
    """The pipeline's own FLAML call, trial logging, servable pipeline, MLflow model and joblib file."""
    urls, labels, vectorizer, x_train, x_val = features
    log_file = tmp_path / "flaml.log"
    automl_search = AutoML()
    automl_search.fit(X_train=x_train, y_train=labels[:400], X_val=x_val, y_val=labels[400:],
                      time_budget=25, estimator_list=config.AUTOML_ESTIMATORS, n_jobs=2,
                      log_file_name=str(log_file), mlflow_logging=False, **config.AUTOML_FIXED)
    trials = read_flaml_log(log_file)
    assert trials and {t["learner"] for t in trials} <= set(config.AUTOML_ESTIMATORS)
    best = best_trial(trials)
    assert best["val_average_precision"] > 0.9

    pipeline = train.serving_pipeline(2, urls[:400], vectorizer, automl_search.model.estimator)
    scores = phishing_scores(pipeline, urls[400:])
    train.assert_scores_equal(scores, automl_search.predict_proba(x_val)[:, 1])

    # MLflow 3 refuses the plain file store, so the round trip uses the same kind of database
    # backend as the real server (SQLite here, Postgres in the stack).
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path / 'mlflow.db'}")
    mlflow.create_experiment("smoke", artifact_location=str(tmp_path / "artifacts"))
    mlflow.set_experiment("smoke")
    with mlflow.start_run(run_name="data-v2"):
        automl.log_trials(trials, 2, best)
        info = mlflow.sklearn.log_model(pipeline, name="model", serialization_format="cloudpickle",
                                        pip_requirements=["scikit-learn"])
    nested = mlflow.search_runs(experiment_names=["smoke"], filter_string="tags.kind = 'automl_trial'")
    assert len(nested) == len(trials)
    reloaded = mlflow.sklearn.load_model(info.model_uri)
    np.testing.assert_allclose(phishing_scores(reloaded, urls[400:]), scores)

    joblib.dump(reloaded, tmp_path / "model.joblib")
    # The API image has no FLAML: the saved pipeline must hold plain scikit-learn / LightGBM /
    # XGBoost estimators, never a FLAML wrapper.
    assert b"flaml" not in (tmp_path / "model.joblib").read_bytes()
    np.testing.assert_allclose(phishing_scores(joblib.load(tmp_path / "model.joblib"), urls[400:]), scores)
