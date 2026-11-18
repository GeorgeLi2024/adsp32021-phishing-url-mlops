"""Figures written to reports/figures (matplotlib, never shown on screen)."""

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay

from phishing import config

matplotlib.use("Agg")   # figures are written to files only


def eda_format_figure(eda: dict, path) -> None:
    """Share of URLs with each format flag, by class (training and validation rows)."""
    rates = _string_keys(eda["format_flag_rate_by_class"])
    flags = ["has_https", "has_www", "is_root_path"]
    figure, axis = plt.subplots(figsize=(6, 3.2))
    width = 0.38
    for offset, (label, name) in zip((-width / 2, width / 2), (("0", "legitimate"), ("1", "phishing"))):
        axis.bar([i + offset for i in range(3)], [rates[label][flag] for flag in flags],
                 width, label=name, color="#2b6cb0" if label == "0" else "#c53030")
    axis.set_xticks(range(3), ["https://", "host starts www.", "no path"])
    axis.set_ylabel("share of URLs")
    axis.set_ylim(0, 1.22)                       # room for the legend above the bars
    axis.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    axis.legend(frameon=False, loc="upper center", ncol=2)
    axis.set_title("URL format flags by class")
    _save(figure, path)


def eda_text_figure(eda: dict, path) -> None:
    """Share of model-text strings that still start with a scheme, a www. prefix or carry a
    path, by class, for one data version."""
    rates = _string_keys(eda["text_format_rate_by_class"])
    columns = ["text_has_scheme", "text_has_www", "text_has_path"]
    figure, axis = plt.subplots(figsize=(6, 3.2))
    width = 0.38
    for offset, (label, name) in zip((-width / 2, width / 2), (("0", "legitimate"), ("1", "phishing"))):
        axis.bar([i + offset for i in range(3)], [rates[label][column] for column in columns],
                 width, label=name, color="#2b6cb0" if label == "0" else "#c53030")
    axis.set_xticks(range(3), ["has scheme", "has www.", "has path"])
    axis.set_ylabel("share of model texts")
    axis.set_ylim(0, 1.22)
    axis.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    axis.legend(frameon=False, loc="upper center", ncol=2)
    axis.set_title(f"Data version {eda['data_version']}: {eda['data_version_name']}")
    _save(figure, path)


def confusion_figure(metrics: dict, path, title: str) -> None:
    """Confusion matrix with the phishing class positive."""
    matrix = np.array([[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]])
    display = ConfusionMatrixDisplay(matrix, display_labels=["legitimate", "phishing"])
    display.plot(cmap="Blues", values_format=",d", colorbar=False)
    display.ax_.set_title(title)
    _save(display.figure_, path)


def trials_figure(trials: list[dict], path) -> None:
    """Every AutoML trial of every data version: validation PR-AUC by estimator, so the
    algorithm selection can be read at a glance next to the MLflow runs table."""
    colors = {"lgbm": "#2b6cb0", "xgboost": "#dd6b20", "lrl1": "#38a169", "lrl2": "#805ad5"}
    figure, axes = plt.subplots(1, len(config.DATA_VERSIONS), figsize=(11, 3.8), sharey=True)
    for axis, version in zip(np.atleast_1d(axes), config.DATA_VERSIONS):
        rows = [t for t in trials if t["data_version"] == version]
        for learner in sorted({t["learner"] for t in rows}):
            points = [t for t in rows if t["learner"] == learner]
            axis.scatter([t["record_id"] for t in points], [t["val_average_precision"] for t in points],
                         s=28, color=colors.get(learner, "#4a5568"), label=learner)
        axis.set_title(f"Data version {version}: {config.DATA_VERSIONS[version]}", fontsize=11)
        axis.set_xlabel("trial")
        axis.legend(frameon=False, fontsize=9, loc="lower right")
    np.atleast_1d(axes)[0].set_ylabel("validation PR-AUC")
    _save(figure, path)


def _string_keys(by_class: dict) -> dict:
    """Class labels are ints in memory and strings after a JSON round trip; use strings."""
    return {str(label): values for label, values in by_class.items()}


def _save(figure, path) -> None:
    """Write and close a figure, creating the folder when needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
