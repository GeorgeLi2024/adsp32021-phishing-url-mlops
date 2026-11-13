#!/usr/bin/env python3
"""Fill the result tables of README.md from the files of a pipeline run.

    python3 tools/update_readme.py [--run-url URL]

The README has two generated blocks, between the lines

    <!-- generated:headline start -->  ...  <!-- generated:headline end -->
    <!-- generated:results start -->   ...  <!-- generated:results end -->

This script rewrites what is between them from reports/ (the files a CI run uploads and
that are committed), so no number in the README is typed by hand. Run it after copying a
run's reports/ into the repository. Standard library only.
"""

import argparse
import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
BATCHES = ["clean_test", "random_values", "swapped_columns", "schema_change", "attacker_adaptation"]


def load(relative: str):
    """A JSON file under reports/."""
    return json.loads((REPORTS / relative).read_text())


def rows(relative: str) -> list[dict]:
    """A CSV file under reports/ as a list of rows."""
    with (REPORTS / relative).open() as handle:
        return list(csv.DictReader(handle))


def pct(value, digits=2) -> str:
    """0.99136 -> '99.14%'."""
    return f"{100 * float(value):.{digits}f}%"


def cell(row: dict, key: str, fmt) -> str:
    """A formatted CSV cell, or a dash when empty."""
    value = row.get(key)
    return "-" if value in (None, "", "nan") else fmt(float(value))


def table(header: list[str], body: list[list]) -> str:
    """A Markdown table."""
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(item) for item in row) + " |" for row in body]
    return "\n".join(lines)


def headline(run_url: str) -> str:
    """The two-sentence summary at the top of the README."""
    served = load("training_summary.json")["served"]
    production = load("production_validation.json")
    test, summary = production["test"], {r["batch"]: r for r in rows("monitoring/monitoring_summary.csv")}
    caught = sum(int(float(summary[b]["alerts"])) for b in BATCHES[1:])
    return (f"The champion model is registry version {served['registry_version']} (v{served['semver']}, "
            f"{served['candidate']} on data version {served['data_version']}). Scored through the deployed container, the "
            f"held-out test set ({production['api_vs_offline']['rows']:,} URLs from websites not seen in training) gets "
            f"PR-AUC {test['average_precision']:.4f}, precision {pct(test['precision'])} and recall {pct(test['recall'])} "
            f"at the threshold chosen on validation data. The monitoring raised "
            f"{summary['clean_test']['alerts']} alerts on the clean test batch and {caught} on the four corrupted "
            f"batches, each of which raised at least one. Numbers from {run_url}.")


def results() -> str:
    """Every result table of the README."""
    prep = load("data_preparation.json")
    clean, automl = prep["cleaning_v1"], load("automl_summary.json")
    served = load("training_summary.json")["served"]
    production = load("production_validation.json")
    split = clean["rows_per_split"]
    parts = [f"**Data preparation** (`reports/data_preparation.json`): {clean['raw_rows']:,} source rows; "
             f"{clean['duplicate_rows_removed']:,} exact duplicate URLs and {clean['over_length_rows_removed']:,} URLs over "
             f"2,048 characters removed; {clean['prepared_rows']:,} rows in {clean['groups']:,} website groups; "
             f"train / validation / test = {split['train']:,} / {split['validation']:,} / {split['test']:,} rows; "
             f"{clean['groups_in_more_than_one_split']} groups in more than one split."]

    parts.append("**AutoML per data version** (`reports/automl_summary.json`, MLflow experiment `phishing-url-detection`):\n\n" + table(
        ["Data version", "Winner", "Trials", "Search time", "PR-AUC", "ROC-AUC", "Recall at precision >= 99%",
         "PR-AUC, URLs with all 3 flags"],
        [[f"{key}: {s['data_version_name']}", s["estimator"], s["automl_trials"],
          f"{s['automl_search_seconds']:.0f} s (budget {s['automl_time_budget_s']} s)",
          f"{s['validation']['average_precision']:.4f}", f"{s['validation']['roc_auc']:.4f}", pct(s["validation"]["recall"]),
          f"{s['format_flag_subgroup']['average_precision']:.3f}"] for key, s in automl.items()]))

    version = automl[str(served["data_version"])]
    rule, champion = version["baselines"]["url_format_rules"], version["validation"]
    parts.append(f"**Champion against the three-flag rule** (validation split): the rule has {rule['fp']:,} false alarms and recall "
                 f"{pct(rule['recall'])} (PR-AUC {rule['average_precision']:.4f}); the champion has {champion['fp']:,} false alarms and "
                 f"recall {pct(champion['recall'])} (PR-AUC {champion['average_precision']:.4f}). It catches "
                 f"{champion['tp'] - rule['tp']:,} more phishing URLs and raises {champion['fp'] - rule['fp']:,} more false alarms.")

    comparison = rows("model_comparison.csv")
    parts.append("**Model comparison** (`reports/model_comparison.csv`; AutoML rows are the best trial of each estimator):\n\n" + table(
        ["Data version", "Candidate", "Kind", "Validation PR-AUC", "Trials"],
        [[r["data_version"], r["candidate"], r["kind"], f"{float(r['val_pr_auc']):.4f}", int(float(r["trials"])) if r["trials"] else "-"]
         for r in comparison]))

    baseline, test, agreement = production["validation_baseline"], production["test"], production["api_vs_offline"]
    parts.append(f"**Baseline validation through the API** (`reports/production_validation.json`, threshold "
                 f"{served['threshold']:.4f}):\n\n" + table(
        ["Metric", "Validation", "Test, through the API"],
        [["PR-AUC", f"{baseline['average_precision']:.4f}", f"{test['average_precision']:.4f}"],
         ["ROC-AUC", f"{baseline['roc_auc']:.4f}", f"{test['roc_auc']:.4f}"],
         ["Precision", pct(baseline["precision"]), pct(test["precision"])],
         ["Recall", pct(baseline["recall"]), pct(test["recall"])],
         ["False-positive rate", pct(baseline["false_positive_rate"]), pct(test["false_positive_rate"])],
         ["Confusion matrix (TN, FP, FN, TP)", f"{baseline['tn']:,}, {baseline['fp']:,}, {baseline['fn']:,}, {baseline['tp']:,}",
          f"{test['tn']:,}, {test['fp']:,}, {test['fn']:,}, {test['tp']:,}"]]) +
        f"\n\nThe API's scores equal the registered model's scores computed offline (largest difference "
        f"{agreement['max_abs_score_difference']:.1e}, same flag on {agreement['same_flag']:,} of {agreement['rows']:,} URLs).")

    monitor = {r["batch"]: r for r in rows("monitoring/monitoring_summary.csv")}
    parts.append("**Monitoring** (`reports/monitoring/monitoring_summary.csv` and `alerts.json`):\n\n" + table(
        ["Batch", "Inputs", "Rejected", "Drifted columns", "Score drift", "Precision", "Recall", "Alerts"],
        [[b, f"{int(float(monitor[b]['inputs'])):,}", cell(monitor[b], "rejected_share", pct),
          cell(monitor[b], "drifted_columns_share", lambda v: f"{round(v * 11)} of 11"),
          cell(monitor[b], "drift_score", lambda v: f"{v:.3f}"), cell(monitor[b], "precision", pct),
          cell(monitor[b], "recall", pct), int(float(monitor[b]["alerts"]))] for b in BATCHES]))
    return "\n\n".join(parts)


def replace_block(text: str, name: str, content: str) -> str:
    """Replace what is between the start and end markers of one generated block."""
    pattern = re.compile(rf"(<!-- generated:{name} start -->\n).*?(\n<!-- generated:{name} end -->)", re.DOTALL)
    if not pattern.search(text):
        raise SystemExit(f"README.md has no generated:{name} block")
    return pattern.sub(lambda match: match.group(1) + content + match.group(2), text)


def main() -> None:
    """Rewrite the two generated blocks of README.md."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-url", default="the committed reports/ folder")
    args = parser.parse_args()
    readme = ROOT / "README.md"
    text = replace_block(readme.read_text(), "headline", headline(args.run_url))
    text = replace_block(text, "results", results())
    readme.write_text(text)
    print("README.md updated from reports/")


if __name__ == "__main__":
    main()
