"""FLAML log parsing, the champion rule and the comparison table."""

import json

import pytest

from phishing import train
from phishing.trials import best_trial, flatten_config, read_flaml_log


def write_log(path, records):
    """A FLAML-style training log: one JSON object per line, then a checkpoint line."""
    lines = [json.dumps(record) for record in records] + [json.dumps({"curr_best_record_id": 1})]
    path.write_text("\n".join(lines) + "\n")


def record(record_id, learner, validation_loss, **config):
    """One trial record as FLAML writes it."""
    return {"record_id": record_id, "iter_per_learner": 1, "logged_metric": None, "trial_time": 2.5,
            "wall_clock_time": 10.0 + record_id, "validation_loss": validation_loss, "config": config,
            "learner": learner, "sample_size": 100}


def test_read_flaml_log_converts_the_loss_back_to_pr_auc(tmp_path):
    """FLAML stores 1 - average precision; the trial table must show PR-AUC, and skip checkpoints."""
    log = tmp_path / "flaml.log"
    write_log(log, [record(0, "lgbm", 0.02, n_estimators=4), record(1, "lrl2", 0.10, C=1.0)])
    trials = read_flaml_log(log)
    assert [t["learner"] for t in trials] == ["lgbm", "lrl2"]
    assert trials[0]["val_average_precision"] == pytest.approx(0.98)
    assert trials[1]["config"] == {"C": 1.0}


def test_flatten_config_unwraps_ml_key():
    """Some FLAML learners nest their hyperparameters under 'ml'."""
    assert flatten_config({"ml": {"C": 2.0}, "FLAML_sample_size": 5}) == {"C": 2.0}
    assert flatten_config({"C": 2.0}) == {"C": 2.0}


def test_best_trial_takes_the_highest_pr_auc_and_the_earlier_on_a_tie():
    """Ties go to the earlier trial (the cheaper configuration FLAML tried first)."""
    trials = [{"record_id": 0, "val_average_precision": 0.9}, {"record_id": 1, "val_average_precision": 0.95},
              {"record_id": 2, "val_average_precision": 0.95}]
    assert best_trial(trials)["record_id"] == 1


def test_champion_is_the_higher_validation_pr_auc_and_ties_go_to_the_lower_data_version():
    """The rule written down before the run (README, config.SELECTION_METRIC)."""
    first = {"data_version": 1, "validation": {"average_precision": 0.9990}}
    second = {"data_version": 2, "validation": {"average_precision": 0.9985}}
    assert train.pick_champion([first, second])["data_version"] == 1
    second["validation"]["average_precision"] = 0.9995
    assert train.pick_champion([first, second])["data_version"] == 2
    second["validation"]["average_precision"] = 0.9990
    assert train.pick_champion([first, second])["data_version"] == 1


def test_comparison_rows_list_baselines_then_best_trial_per_estimator():
    """One row per baseline and one per AutoML estimator, with the winner marked."""
    baselines = [{"name": "majority_class", "threshold": None,
                  "validation": {"average_precision": 0.4, "roc_auc": 0.5, "recall": 0.0},
                  "format_flag_subgroup": {"average_precision": 0.01}}]
    trials = [{"learner": "lgbm", "val_average_precision": 0.97}, {"learner": "lgbm", "val_average_precision": 0.99},
              {"learner": "lrl2", "val_average_precision": 0.95}]
    rows = train.comparison_rows(1, baselines, trials, "lgbm")
    assert [r["candidate"] for r in rows] == ["majority_class", "automl_lgbm", "automl_lrl2"]
    assert rows[1]["val_pr_auc"] == 0.99 and rows[1]["trials"] == 2 and rows[1]["selected"] is True
    assert rows[2]["selected"] is False and rows[0]["kind"] == "baseline"


def test_assert_scores_equal_accepts_tiny_differences_and_rejects_real_ones():
    """The servable pipeline must reproduce the model FLAML evaluated."""
    assert train.assert_scores_equal([0.1, 0.2], [0.1, 0.2 + 1e-9]) < 1e-6
    with pytest.raises(ValueError):
        train.assert_scores_equal([0.1, 0.2], [0.1, 0.3])
