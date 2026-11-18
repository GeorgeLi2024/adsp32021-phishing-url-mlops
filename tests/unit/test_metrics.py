"""The operating-point rule (defect X1) and the confusion-matrix metrics."""

import numpy as np
import pytest

from phishing.metrics import classification_metrics, threshold_for_precision


def test_threshold_takes_the_best_recall_that_meets_the_precision():
    """Three phishing URLs ranked above the first legitimate one: flag at 0.7."""
    y = np.array([1, 1, 1, 0, 1, 0, 0])
    scores = np.array([0.9, 0.8, 0.7, 0.6, 0.4, 0.3, 0.2])
    assert threshold_for_precision(y, scores, 0.99) == pytest.approx(0.7)


def test_threshold_is_the_highest_among_equal_recalls():
    """Defect X1: with several thresholds at the best recall, the code (and the text) take
    the HIGHEST, not the lowest, because it flags fewer legitimate URLs."""
    y = np.array([1] * 200 + [0])
    scores = np.concatenate([np.linspace(0.91, 0.99, 200), [0.5]])
    # At 0.5 precision is 200/201 = 0.995 and recall 1.0; at 0.91 precision is 1.0 and recall 1.0.
    assert threshold_for_precision(y, scores, 0.99) == pytest.approx(0.91)


def test_threshold_is_none_when_the_precision_cannot_be_reached():
    """A useless score never reaches 99% precision."""
    y = np.array([0, 1, 0, 1])
    scores = np.array([0.9, 0.8, 0.7, 0.6])
    assert threshold_for_precision(y, scores, 0.99) is None


def test_classification_metrics_confusion_matrix():
    """Counts, rates and F1 at a threshold, phishing positive."""
    y = np.array([1, 1, 0, 0, 1])
    scores = np.array([0.9, 0.4, 0.6, 0.1, 0.8])
    metrics = classification_metrics(y, scores, 0.5)
    assert (metrics["tp"], metrics["fp"], metrics["tn"], metrics["fn"]) == (2, 1, 1, 1)
    assert metrics["precision"] == pytest.approx(2 / 3) and metrics["recall"] == pytest.approx(2 / 3)
    assert metrics["false_positive_rate"] == pytest.approx(0.5)
    assert metrics["f1"] == pytest.approx(2 / 3)


def test_unreachable_threshold_flags_nothing():
    """With no threshold, nothing is flagged: recall 0, precision 0."""
    metrics = classification_metrics([0, 1], [0.2, 0.9], None)
    assert metrics["tp"] == 0 and metrics["recall"] == 0.0 and metrics["precision"] == 0.0
