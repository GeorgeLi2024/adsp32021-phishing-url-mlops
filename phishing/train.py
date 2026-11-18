"""Baseline models, the servable pipeline and the champion rule.

The AutoML search itself is in automl.py. This file holds what surrounds it:

- the two baselines logged beside the AutoML trials (`majority_class` reads nothing,
  `url_format_rules` reads the three URL format flags), to show how much the URL text
  adds beyond the format;
- the servable pipeline: normalization (data version 2 only), the fitted TF-IDF
  vectorizer and the fitted classifier, which takes a RAW URL string whatever the
  data version, so the API input never changes;
- the champion rule, written down before any run.
"""

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from phishing import config
from phishing.features import format_flags, normalize_urls
from phishing.metrics import all_format_flags, classification_metrics, phishing_scores, threshold_for_precision


# =============================================================================
# 1. Baselines
# =============================================================================

def make_baseline(name: str) -> Pipeline:
    """An unfitted baseline pipeline. Both read the raw URL, because the format flags
    (https, www, path) do not exist in the version 2 model text."""
    if name == "majority_class":
        classifier = DummyClassifier(strategy="prior")
    elif name == "url_format_rules":
        classifier = LogisticRegression(C=1.0, max_iter=1000)
    else:
        raise ValueError(f"Unknown baseline {name}")
    return Pipeline([("format_flags", FunctionTransformer(format_flags)), ("classifier", classifier)])


def evaluate_scores(y_val, scores, validation_urls) -> dict:
    """Threshold on the validation scores, then the metrics at that threshold for the
    whole validation set and for the hard subgroup of URLs that have all three
    legitimate format flags."""
    threshold = threshold_for_precision(y_val, scores, config.TARGET_PRECISION)
    flags = all_format_flags(validation_urls)
    return {"threshold": threshold,
            "validation": classification_metrics(y_val, scores, threshold),
            "format_flag_subgroup": classification_metrics(y_val[flags], scores[flags], threshold)}


def fit_baseline(name: str, train: pd.DataFrame, validation: pd.DataFrame) -> dict:
    """Fit one baseline on the training rows and evaluate it on validation."""
    model = make_baseline(name)
    model.fit(train["url"], train[config.TARGET].to_numpy())
    scores = phishing_scores(model, validation["url"])
    result = evaluate_scores(validation[config.TARGET].to_numpy(), scores, validation["url"])
    result["name"] = name
    return result


# =============================================================================
# 2. The servable pipeline
# =============================================================================

def serving_pipeline(version: int, train_urls, vectorizer, classifier) -> Pipeline:
    """Raw URL in, phishing probability out, assembled from already fitted parts.

    Data version 2 trained on normalized text, so its pipeline starts with the same
    normalization; version 1 trained on the raw URL and needs no such step.
    """
    steps = []
    if version == 2:
        steps.append(("normalize", FunctionTransformer(normalize_urls, validate=False).fit(train_urls)))
    steps += [("tfidf", vectorizer), ("classifier", classifier)]
    return Pipeline(steps)


# =============================================================================
# 3. Champion rule
# =============================================================================

def pick_champion(candidates: list[dict]) -> dict:
    """The candidate with the highest validation PR-AUC (`config.SELECTION_METRIC`).
    A tie goes to the lower data version, the simpler text. Decided before the run."""
    return max(candidates, key=lambda c: (c["validation"]["average_precision"], -c["data_version"]))


def comparison_rows(version: int, baselines: list[dict], trials: list[dict], best_name: str) -> list[dict]:
    """The model comparison table for one data version: the baselines, the best trial
    of each AutoML estimator, and which row is the AutoML winner."""
    rows = [{"data_version": version, "candidate": b["name"], "kind": "baseline",
             "val_pr_auc": b["validation"]["average_precision"],
             "val_roc_auc": b["validation"]["roc_auc"],
             "val_recall_at_p99": b["validation"]["recall"] if b["threshold"] is not None else 0.0,
             "val_pr_auc_format_flag_subgroup": b["format_flag_subgroup"]["average_precision"],
             "trials": None, "selected": False} for b in baselines]
    for learner in sorted({t["learner"] for t in trials}):
        own = [t for t in trials if t["learner"] == learner]
        best = max(own, key=lambda t: t["val_average_precision"])
        rows.append({"data_version": version, "candidate": f"automl_{learner}", "kind": "automl_best_trial",
                     "val_pr_auc": best["val_average_precision"], "val_roc_auc": None,
                     "val_recall_at_p99": None, "val_pr_auc_format_flag_subgroup": None,
                     "trials": len(own), "selected": learner == best_name})
    return rows


def assert_scores_equal(scores_a, scores_b, tolerance: float = 1e-6) -> float:
    """Largest absolute difference between two score arrays; raises when it exceeds the
    tolerance. Used to prove the servable pipeline equals the model FLAML evaluated."""
    difference = float(np.max(np.abs(np.asarray(scores_a) - np.asarray(scores_b))))
    if difference > tolerance:
        raise ValueError(f"Scores differ by {difference}")
    return difference
