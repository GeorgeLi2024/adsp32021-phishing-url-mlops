"""Model training, evaluation and experiment tracking with MLflow.

Every candidate algorithm in config.CANDIDATES is trained on the training split and
scored on the validation split. Each candidate is one MLflow run (nested under one
"model selection" run), so the MLflow UI shows the algorithms side by side. The
candidate with the highest validation PR-AUC is logged as a model and registered.
The test split is not read here.
"""

import time

import matplotlib
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import sklearn
from mlflow.models import infer_signature
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import (ConfusionMatrixDisplay, average_precision_score, confusion_matrix,
                             precision_recall_curve, roc_auc_score)
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from phishing import config
from phishing.data import model_data
from phishing.features import FORMAT_FLAGS, format_flags, url_features

matplotlib.use("Agg")  # figures are written to files, never shown

ALGORITHMS = {"DummyClassifier": DummyClassifier, "LogisticRegression": LogisticRegression,
              "SGDClassifier": SGDClassifier, "ComplementNB": ComplementNB}


# =============================================================================
# 1. Metrics
# =============================================================================

def threshold_for_precision(y_true, scores, target_precision: float):
    """Lowest score threshold whose precision is at least `target_precision`, which
    gives the highest recall at that precision. None if no threshold reaches it."""
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    reaches_target = precision[:-1] >= target_precision   # the last point has no threshold
    if not reaches_target.any():
        return None
    best_recall = recall[:-1][reaches_target].max()
    # Among thresholds with the best recall, keep the highest (fewest false alarms).
    candidates = np.flatnonzero(reaches_target & (recall[:-1] == best_recall))
    return float(thresholds[candidates[-1]])


def classification_metrics(y_true, scores, threshold) -> dict:
    """PR-AUC (average precision), ROC-AUC, and the confusion matrix at `threshold`."""
    y_true = np.asarray(y_true)
    metrics = {"average_precision": average_precision_score(y_true, scores),
               "roc_auc": roc_auc_score(y_true, scores)}
    if threshold is None:  # the precision target cannot be met: nothing is flagged
        flagged = np.zeros_like(y_true)
    else:
        flagged = (np.asarray(scores) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, flagged, labels=[0, 1]).ravel()
    metrics.update({
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "false_positive_rate": fp / (fp + tn) if fp + tn else 0.0,
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
    })
    p, r = metrics["precision"], metrics["recall"]
    metrics["f1"] = 2 * p * r / (p + r) if p + r else 0.0
    return metrics


def all_format_flags(urls) -> np.ndarray:
    """True for URLs that have https, www and an empty path, the format every
    legitimate URL in this dataset has (see the EDA)."""
    return url_features(urls)[FORMAT_FLAGS].all(axis=1).to_numpy()


# =============================================================================
# 2. Candidate models
# =============================================================================

def make_classifier(candidate: dict):
    return ALGORITHMS[candidate["algorithm"]](**candidate["params"])


def fit_candidates(train: pd.DataFrame):
    """Fit every candidate. The TF-IDF vocabulary is learned once from the training
    URLs and shared by the text models, so they differ only in the algorithm."""
    y_train = train[config.TARGET].to_numpy()
    vectorizer = TfidfVectorizer(**config.TFIDF_PARAMS)
    start = time.perf_counter()
    train_tfidf = vectorizer.fit_transform(train["url"])
    # Plain Python ints in the vocabulary (it holds numpy ints): MLflow saves sklearn
    # models with skops, which stores each numpy scalar as a separate array and takes
    # minutes for 100,000 of them. Predictions are unchanged.
    vectorizer.vocabulary_ = {term: int(index) for term, index in vectorizer.vocabulary_.items()}
    tfidf_seconds = time.perf_counter() - start

    fitted = {}
    for name, candidate in config.CANDIDATES.items():
        classifier = make_classifier(candidate)
        start = time.perf_counter()
        if candidate["features"] == "tfidf":
            classifier.fit(train_tfidf, y_train)
            model = Pipeline([("tfidf", vectorizer), ("classifier", classifier)])
        else:  # the majority-class and format-rules baselines read the three format flags
            model = Pipeline([("format_flags", FunctionTransformer(format_flags)),
                              ("classifier", classifier)])
            model.fit(train["url"], y_train)
        fitted[name] = (model, time.perf_counter() - start)
    return fitted, vectorizer, tfidf_seconds


def phishing_scores(model, urls) -> np.ndarray:
    """Probability of the phishing class (column 1)."""
    return model.predict_proba(urls)[:, 1]


# =============================================================================
# 3. Experiment tracking and model selection
# =============================================================================

def setup_mlflow() -> str:
    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    if mlflow.get_experiment_by_name(config.EXPERIMENT_NAME) is None:
        config.MLFLOW_ARTIFACT_DIR.mkdir(exist_ok=True)
        mlflow.create_experiment(config.EXPERIMENT_NAME,
                                 artifact_location=config.MLFLOW_ARTIFACT_DIR.as_uri())
    mlflow.set_experiment(config.EXPERIMENT_NAME)
    return config.EXPERIMENT_NAME


def confusion_figure(metrics: dict, path, title: str) -> None:
    matrix = np.array([[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]])
    display = ConfusionMatrixDisplay(matrix, display_labels=["legitimate", "phishing"])
    display.plot(cmap="Blues", values_format=",d", colorbar=False)
    display.ax_.set_title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def train_and_select(data_versions: dict) -> dict:
    """Train all candidates, log each to MLflow, pick the best on validation PR-AUC,
    log that model with its threshold, and register it. Returns the selection summary."""
    setup_mlflow()
    data = model_data()
    train = data[data["split"] == "train"].reset_index(drop=True)
    validation = data[data["split"] == "validation"].reset_index(drop=True)
    y_val = validation[config.TARGET].to_numpy()
    flags_val = all_format_flags(validation["url"])

    with mlflow.start_run(run_name="model-selection") as parent:
        mlflow.log_params({"urls_table_version": data_versions["prepared"],
                           "raw_data_version": data_versions["raw"],
                           "train_rows": len(train), "validation_rows": len(validation),
                           "selection_metric": config.SELECTION_METRIC,
                           "target_precision": config.TARGET_PRECISION, "seed": config.SEED})
        mlflow.log_input(mlflow.data.from_pandas(train, name="urls_v1_train",
                                                 targets=config.TARGET), context="training")
        mlflow.log_input(mlflow.data.from_pandas(validation, name="urls_v1_validation",
                                                 targets=config.TARGET), context="validation")

        fitted, vectorizer, tfidf_seconds = fit_candidates(train)
        mlflow.log_metric("tfidf_fit_seconds", tfidf_seconds)
        mlflow.log_param("tfidf_vocabulary_size", len(vectorizer.vocabulary_))

        results = {}
        for name, (model, fit_seconds) in fitted.items():
            candidate = config.CANDIDATES[name]
            scores = phishing_scores(model, validation["url"])
            threshold = threshold_for_precision(y_val, scores, config.TARGET_PRECISION)
            val = classification_metrics(y_val, scores, threshold)
            subgroup = classification_metrics(y_val[flags_val], scores[flags_val], threshold)
            results[name] = {"model": model, "scores": scores, "threshold": threshold,
                             "validation": val, "format_flag_subgroup": subgroup}
            with mlflow.start_run(run_name=name, nested=True):
                mlflow.set_tags({"candidate": name, "algorithm": candidate["algorithm"],
                                 "features": candidate["features"]})
                mlflow.log_params({"algorithm": candidate["algorithm"],
                                   "features": candidate["features"],
                                   "urls_table_version": data_versions["prepared"],
                                   **{f"clf_{k}": v for k, v in candidate["params"].items()}})
                if candidate["features"] == "tfidf":
                    mlflow.log_params({f"tfidf_{k}": v for k, v in config.TFIDF_PARAMS.items()})
                mlflow.log_metrics({
                    "val_average_precision": val["average_precision"],
                    "val_roc_auc": val["roc_auc"],
                    "val_recall_at_99_precision": val["recall"] if threshold is not None else 0.0,
                    "val_precision": val["precision"], "val_f1": val["f1"],
                    "val_false_positive_rate": val["false_positive_rate"],
                    "val_average_precision_format_flag_subgroup": subgroup["average_precision"],
                    "fit_seconds": fit_seconds,
                })
                mlflow.log_param("threshold", "unreachable" if threshold is None else round(threshold, 6))
            print(f"{name:26s} PR-AUC {val['average_precision']:.4f}  ROC-AUC {val['roc_auc']:.4f}  "
                  f"recall@P>=0.99 {val['recall'] if threshold is not None else 0:.4f}")

        # Selection: highest validation PR-AUC.
        best_name = max(results, key=lambda n: results[n]["validation"]["average_precision"])
        best = results[best_name]
        if best["threshold"] is None:
            raise ValueError(f"{best_name} cannot reach precision {config.TARGET_PRECISION}")
        val = best["validation"]
        mlflow.set_tag("selected_candidate", best_name)
        mlflow.log_params({"selected_candidate": best_name, "threshold": best["threshold"]})
        mlflow.log_metrics({f"selected_val_{k}": float(v) for k, v in val.items()})

        # Figures and the comparison table, saved with the run.
        figures = config.REPORTS_DIR / "figures"
        figures.mkdir(parents=True, exist_ok=True)
        confusion_figure(val, figures / "validation_confusion_matrix.png",
                         f"Validation, threshold {best['threshold']:.3f}")
        comparison = pd.DataFrame([
            {"candidate": n, "algorithm": config.CANDIDATES[n]["algorithm"],
             "val_pr_auc": r["validation"]["average_precision"], "val_roc_auc": r["validation"]["roc_auc"],
             "val_recall_at_p99": r["validation"]["recall"] if r["threshold"] is not None else 0.0,
             "val_pr_auc_format_flag_subgroup": r["format_flag_subgroup"]["average_precision"],
             "fit_seconds": fitted[n][1]}
            for n, r in results.items()]).sort_values("val_pr_auc", ascending=False)
        comparison.to_csv(config.REPORTS_DIR / "model_comparison.csv", index=False)
        mlflow.log_artifact(str(figures / "validation_confusion_matrix.png"), "figures")
        mlflow.log_artifact(str(config.REPORTS_DIR / "model_comparison.csv"))

        # Log the selected model and register it in the Model Registry.
        examples = validation["url"].head(5).tolist()
        signature = infer_signature(np.array(examples, dtype=object),
                                    phishing_scores(best["model"], examples))
        info = mlflow.sklearn.log_model(
            best["model"], name="model", signature=signature, input_example=examples,
            registered_model_name=config.REGISTERED_MODEL_NAME,
            pip_requirements=["scikit-learn==" + sklearn.__version__])

        # Monitoring baseline: the validation URLs as the model saw them.
        reference = url_features(validation["url"])
        reference["score"] = best["scores"]
        reference["flagged"] = (best["scores"] >= best["threshold"]).astype(int)
        reference[config.TARGET] = y_val
        config.MONITORING_DATA_DIR.mkdir(parents=True, exist_ok=True)
        reference.to_parquet(config.REFERENCE_FILE, index=False)
        mlflow.log_artifact(str(config.REFERENCE_FILE), "monitoring")

        return {"run_id": parent.info.run_id, "model_uri": info.model_uri,
                "registered_version": info.registered_model_version,
                "selected_candidate": best_name, "threshold": best["threshold"],
                "validation": {k: float(v) for k, v in val.items()},
                "format_flag_subgroup": {k: float(v) for k, v in best["format_flag_subgroup"].items()},
                "comparison": comparison.to_dict("records")}
