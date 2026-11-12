"""AutoML search (FLAML) per data version, tracked in MLflow.

For one data version this module:
  1. builds the character n-gram TF-IDF features (fitted on training URLs only),
  2. fits the two baselines (train.py),
  3. lets FLAML search estimators and hyperparameters under a fixed time budget,
     scoring every trial by PR-AUC on the validation split,
  4. logs every trial as a nested MLflow run (estimator, hyperparameters, metrics),
  5. assembles the winner into a servable pipeline (raw URL in), evaluates it, sets
     the operating threshold on validation, and logs and registers the model.

MLflow layout: experiment `phishing-url-detection` > one parent run per data version
(`data-v1`, `data-v2`) > nested runs for the baselines, one run per FLAML trial and
`automl-best`.

FLAML's own MLflow integration is switched off (`mlflow_logging=False`): it would log a
model for the best trial into the parent run and create extra helper runs in the
experiment. Instead the trials are read back from FLAML's training log, whose records
hold exactly the configuration and validation loss of every trial.

The test split is not read here: `data.model_data` returns training and validation rows.
"""

import hashlib
import json
import time

import cloudpickle
import lightgbm
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import sklearn
import xgboost
from flaml import AutoML
from mlflow.models import infer_signature
from sklearn.feature_extraction.text import TfidfVectorizer

from phishing import config, data, figures, train
from phishing.features import url_features
from phishing.jsonio import write_json
from phishing.metrics import phishing_scores
from phishing.trials import best_trial, read_flaml_log


# =============================================================================
# 1. Configuration identity (TA, Assignment 3: keep feature versions and
#    experiment configurations clearly identified)
# =============================================================================

def settings_hash(version: int) -> str:
    """Short hash of everything that defines this experiment: data version, feature
    settings and AutoML settings (not the run id or the time of day)."""
    payload = {"data_version": version, "data_version_name": config.DATA_VERSIONS[version],
               "feature_version": config.FEATURE_VERSION, "tfidf": config.TFIDF_PARAMS,
               "automl": {**config.AUTOML_FIXED, "estimators": config.AUTOML_ESTIMATORS,
                          "time_budget_s": config.AUTOML_TIME_BUDGET_S, "n_jobs": config.AUTOML_N_JOBS},
               "target_precision": config.TARGET_PRECISION, "split_seed": config.SEED}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:12]


def setup_mlflow() -> None:
    """Point the client at the tracking server and select (or create) the experiment."""
    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    mlflow.set_experiment(config.EXPERIMENT_NAME)


# =============================================================================
# 2. FLAML trials
# =============================================================================

def log_trials(trials: list[dict], version: int, best: dict) -> None:
    """One nested MLflow run per FLAML trial: estimator, hyperparameters, metrics."""
    for trial in trials:
        with mlflow.start_run(run_name=f"trial-{trial['record_id']:03d}-{trial['learner']}", nested=True):
            mlflow.set_tags({"kind": "automl_trial", "estimator": trial["learner"],
                             "flaml.best_run": str(trial is best)})
            mlflow.log_params({"estimator": trial["learner"], "data_version": version,
                               "feature_version": config.FEATURE_VERSION,
                               **{f"hp_{key}": value for key, value in trial["config"].items()}})
            mlflow.log_metrics({"val_average_precision": trial["val_average_precision"],
                                "trial_seconds": trial["trial_time"],
                                "search_wall_clock_seconds": trial["wall_clock_time"]})


# =============================================================================
# 3. One data version, end to end
# =============================================================================

def run_automl(version: int) -> dict:
    """Search, track, evaluate, log and register the best model for one data version.
    Returns the summary that the register and export steps read."""
    setup_mlflow()
    rows = data.model_data(version)
    train_rows = rows[rows["split"] == "train"].reset_index(drop=True)
    validation = rows[rows["split"] == "validation"].reset_index(drop=True)
    y_train = train_rows[config.TARGET].to_numpy()
    y_val = validation[config.TARGET].to_numpy()
    config.STATE_DIR.mkdir(parents=True, exist_ok=True)
    flaml_log = config.STATE_DIR / f"flaml_v{version}.log"
    flaml_log.unlink(missing_ok=True)

    with mlflow.start_run(run_name=f"data-v{version}") as parent:
        # Everything that identifies this experiment, on the parent run.
        mlflow.set_tags({"data_version": str(version), "data_version_name": config.DATA_VERSIONS[version],
                         "feature_version": config.FEATURE_VERSION, "git_sha": config.GIT_SHA,
                         "settings_hash": settings_hash(version)})
        mlflow.log_params({"data_version": version, "urls_table_version": version,
                           "raw_data_version": config.RAW_DATA_VERSION,
                           "feature_version": config.FEATURE_VERSION, "settings_hash": settings_hash(version),
                           "train_rows": len(train_rows), "validation_rows": len(validation),
                           "selection_metric": config.SELECTION_METRIC,
                           "target_precision": config.TARGET_PRECISION, "seed": config.SEED,
                           "automl_estimators": ",".join(config.AUTOML_ESTIMATORS),
                           "automl_time_budget_s": config.AUTOML_TIME_BUDGET_S,
                           "automl_n_jobs": config.AUTOML_N_JOBS,
                           **{f"tfidf_{key}": value for key, value in config.TFIDF_PARAMS.items()},
                           **{f"automl_{key}": value for key, value in config.AUTOML_FIXED.items()}})

        # --- Features: TF-IDF fitted on the training text only ---
        started = time.perf_counter()
        vectorizer = TfidfVectorizer(**config.TFIDF_PARAMS)
        x_train = vectorizer.fit_transform(train_rows["text"])
        x_val = vectorizer.transform(validation["text"])
        mlflow.log_metric("tfidf_fit_seconds", time.perf_counter() - started)
        mlflow.log_param("tfidf_vocabulary_size", len(vectorizer.vocabulary_))
        print(f"TF-IDF matrix {x_train.shape}, {x_train.nnz:,} non-zero values")

        # --- Baselines, logged beside the AutoML trials ---
        baselines = []
        for name in config.BASELINES:
            result = train.fit_baseline(name, train_rows, validation)
            baselines.append(result)
            with mlflow.start_run(run_name=name, nested=True):
                mlflow.set_tags({"kind": "baseline", "estimator": name})
                mlflow.log_params({"data_version": version, "description": config.BASELINES[name],
                                   "threshold": "unreachable" if result["threshold"] is None
                                   else round(result["threshold"], 6)})
                mlflow.log_metrics({
                    "val_average_precision": result["validation"]["average_precision"],
                    "val_roc_auc": result["validation"]["roc_auc"],
                    "val_recall_at_99_precision": result["validation"]["recall"] if result["threshold"] else 0.0,
                    "val_average_precision_format_flag_subgroup":
                        result["format_flag_subgroup"]["average_precision"]})
            print(f"baseline {name:18s} PR-AUC {result['validation']['average_precision']:.4f}")

        # --- AutoML search ---
        automl = AutoML()
        started = time.perf_counter()
        automl.fit(X_train=x_train, y_train=y_train, X_val=x_val, y_val=y_val,
                   time_budget=config.AUTOML_TIME_BUDGET_S, estimator_list=config.AUTOML_ESTIMATORS,
                   n_jobs=config.AUTOML_N_JOBS, log_file_name=str(flaml_log), mlflow_logging=False,
                   **config.AUTOML_FIXED)
        search_seconds = time.perf_counter() - started
        trials = read_flaml_log(flaml_log)
        if not trials:
            raise RuntimeError("FLAML finished without a single completed trial; raise AUTOML_TIME_BUDGET_S")
        best = best_trial(trials)
        print(f"FLAML ran {len(trials)} trials in {search_seconds:.0f}s; best {best['learner']} "
              f"PR-AUC {best['val_average_precision']:.4f} (FLAML best_estimator: {automl.best_estimator})")
        log_trials(trials, version, best)
        mlflow.log_artifact(str(flaml_log), "flaml")
        mlflow.log_metrics({"automl_trials": len(trials), "automl_search_seconds": search_seconds})

        # --- The servable pipeline, proven equal to the model FLAML evaluated ---
        classifier = automl.model.estimator
        pipeline = train.serving_pipeline(version, train_rows["url"], vectorizer, classifier)
        scores = phishing_scores(pipeline, validation["url"])
        flaml_scores = automl.predict_proba(x_val)[:, 1]
        score_difference = train.assert_scores_equal(scores, flaml_scores)
        evaluation = train.evaluate_scores(y_val, scores, validation["url"])
        if evaluation["threshold"] is None:
            raise ValueError(f"The {best['learner']} model cannot reach precision {config.TARGET_PRECISION}")
        metrics = evaluation["validation"]
        ap_gap = abs(metrics["average_precision"] - best["val_average_precision"])

        # --- Reference data for the monitoring: validation rows as the model scored them ---
        reference = url_features(validation["url"])
        reference["score"] = scores
        reference["flagged"] = (scores >= evaluation["threshold"]).astype(int)
        reference[config.TARGET] = y_val
        reference_path = config.STATE_DIR / f"reference_v{version}.parquet"
        reference.to_parquet(reference_path, index=False)

        # --- Figures and the comparison table ---
        figure_dir = config.REPORTS_DIR / "figures"
        confusion_path = figure_dir / f"validation_confusion_matrix_v{version}.png"
        figures.confusion_figure(metrics, confusion_path,
                                 f"Data version {version}, validation, threshold {evaluation['threshold']:.3f}")
        comparison = train.comparison_rows(version, baselines, trials, best["learner"])
        comparison_path = config.STATE_DIR / f"comparison_v{version}.csv"
        pd.DataFrame(comparison).to_csv(comparison_path, index=False)

        # --- automl-best: the model that will be registered ---
        with mlflow.start_run(run_name="automl-best", nested=True) as best_run:
            mlflow.set_tags({"kind": "automl_best", "estimator": best["learner"],
                             "data_version": str(version), "feature_version": config.FEATURE_VERSION})
            mlflow.log_params({"estimator": best["learner"], "data_version": version,
                               "threshold": round(evaluation["threshold"], 6),
                               **{f"hp_{key}": value for key, value in best["config"].items()}})
            mlflow.log_metrics({
                "val_average_precision": metrics["average_precision"], "val_roc_auc": metrics["roc_auc"],
                "val_recall_at_99_precision": metrics["recall"], "val_precision": metrics["precision"],
                "val_f1": metrics["f1"], "val_false_positive_rate": metrics["false_positive_rate"],
                "val_average_precision_format_flag_subgroup":
                    evaluation["format_flag_subgroup"]["average_precision"],
                "flaml_pipeline_ap_difference": ap_gap, "flaml_pipeline_score_difference": score_difference})
            mlflow.log_artifact(str(confusion_path), "figures")
            mlflow.log_artifact(str(comparison_path), "comparison")
            mlflow.log_artifact(str(reference_path), "monitoring")
            examples = validation["url"].head(5).tolist()
            signature = infer_signature(np.array(examples, dtype=object), phishing_scores(pipeline, examples))
            # cloudpickle, not skops: the pipeline holds LightGBM / XGBoost estimators and a
            # function step, and this project is the only producer and consumer of the file.
            info = mlflow.sklearn.log_model(
                pipeline, name="model", signature=signature, input_example=examples,
                registered_model_name=config.REGISTERED_MODEL_NAME,
                serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
                pip_requirements=[f"scikit-learn=={sklearn.__version__}", f"lightgbm=={lightgbm.__version__}",
                                  f"xgboost=={xgboost.__version__}", f"cloudpickle=={cloudpickle.__version__}"])

        summary = {
            "data_version": version, "data_version_name": config.DATA_VERSIONS[version],
            "feature_version": config.FEATURE_VERSION, "settings_hash": settings_hash(version),
            "parent_run_id": parent.info.run_id, "best_run_id": best_run.info.run_id,
            "model_uri": info.model_uri, "registered_version": int(info.registered_model_version),
            "estimator": best["learner"], "best_config": best["config"],
            "threshold": evaluation["threshold"], "validation": metrics,
            "format_flag_subgroup": evaluation["format_flag_subgroup"],
            "baselines": {b["name"]: b["validation"] for b in baselines},
            "automl_trials": len(trials), "automl_search_seconds": search_seconds,
            "automl_time_budget_s": config.AUTOML_TIME_BUDGET_S,
            "flaml_pipeline_ap_difference": ap_gap, "train_rows": len(train_rows),
            "validation_rows": len(validation), "tfidf_vocabulary_size": len(vectorizer.vocabulary_),
            "reference_file": str(reference_path), "comparison_file": str(comparison_path),
            "trials": [{"data_version": version, **trial} for trial in trials],
        }
    write_json(config.STATE_DIR / f"automl_v{version}.json", summary)
    print(f"data version {version}: {best['learner']}, validation PR-AUC {metrics['average_precision']:.4f}, "
          f"threshold {evaluation['threshold']:.4f}, registry version {summary['registered_version']}")
    return summary
