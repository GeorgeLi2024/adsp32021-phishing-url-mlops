"""Evaluation metrics and the operating-point rule.

Model selection uses PR-AUC (average precision) of the phishing class. The model is
then deployed at one threshold, chosen on validation data by `threshold_for_precision`,
and the threshold never changes after test data has been seen.
"""

import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve, roc_auc_score

from phishing.features import FORMAT_FLAGS, url_features


def threshold_for_precision(y_true, scores, target_precision: float):
    """The operating threshold: among all score thresholds whose precision is at least
    `target_precision`, take those with the best recall, and of those the highest one
    (the fewest false alarms). Returns None if no threshold reaches the precision.

    Several thresholds can share the best recall when the scores between them belong
    to legitimate URLs only; the highest of them flags fewer legitimate URLs for the
    same number of phishing URLs caught.
    """
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    reaches_target = precision[:-1] >= target_precision   # the last point has no threshold
    if not reaches_target.any():
        return None
    best_recall = recall[:-1][reaches_target].max()
    candidates = np.flatnonzero(reaches_target & (recall[:-1] == best_recall))
    return float(thresholds[candidates[-1]])   # thresholds are ascending: last = highest


def classification_metrics(y_true, scores, threshold) -> dict:
    """PR-AUC (average precision), ROC-AUC, and the confusion matrix at `threshold`."""
    y_true = np.asarray(y_true)
    scores = np.asarray(scores, dtype=float)
    metrics = {"average_precision": float(average_precision_score(y_true, scores)),
               "roc_auc": float(roc_auc_score(y_true, scores))}
    if threshold is None:  # the precision target cannot be met: nothing is flagged
        flagged = np.zeros_like(y_true)
    else:
        flagged = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, flagged, labels=[0, 1]).ravel()
    metrics.update({
        "precision": float(tp / (tp + fp)) if tp + fp else 0.0,
        "recall": float(tp / (tp + fn)) if tp + fn else 0.0,
        "false_positive_rate": float(fp / (fp + tn)) if fp + tn else 0.0,
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
    })
    p, r = metrics["precision"], metrics["recall"]
    metrics["f1"] = 2 * p * r / (p + r) if p + r else 0.0
    return metrics


def all_format_flags(urls) -> np.ndarray:
    """True for URLs that have https, www and an empty path, the format every
    legitimate URL in this dataset has (see the EDA)."""
    return url_features(urls)[FORMAT_FLAGS].all(axis=1).to_numpy()


def phishing_scores(model, urls) -> np.ndarray:
    """Probability of the phishing class (column 1) for raw URLs."""
    return model.predict_proba(list(urls))[:, 1]
