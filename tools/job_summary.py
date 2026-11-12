#!/usr/bin/env python3
"""Markdown summary of a pipeline run for the GitHub Actions job summary page.

    python tools/job_summary.py >> "$GITHUB_STEP_SUMMARY"

Reads the reports/ files the run wrote and prints the numbers a reader wants first:
the registered models, the champion, the API-versus-offline agreement, test performance
and the monitoring outcome per batch. Missing files are listed instead of crashing,
because this runs even when the pipeline failed part-way. Standard library only.
"""

import csv
import json
from pathlib import Path

REPORTS = Path(__file__).resolve().parent.parent / "reports"


def load(relative: str):
    """A JSON file under reports/, or None when the run did not get that far."""
    path = REPORTS / relative
    return json.loads(path.read_text()) if path.exists() else None


def main() -> None:
    """Print the summary."""
    print("## Pipeline results\n")
    training = load("training_summary.json")
    if training:
        served = training["served"]
        print(f"**Champion:** registry version {served['registry_version']} = v{served['semver']} "
              f"({served['candidate']}, data version {served['data_version']}), threshold {served['threshold']:.4f}\n")
        print("| Registry version | Semver | Data version | Estimator | Validation PR-AUC |\n|---|---|---|---|---|")
        for version in training["registered"]["versions"]:
            print(f"| {version['registry_version']} | {version['semver']} | {version['data_version']} | "
                  f"{version['estimator']} | {version['val_average_precision']:.4f} |")
        print()
    else:
        print("Training did not finish: no reports/training_summary.json.\n")

    production = load("production_validation.json")
    if production and "test" in production:
        agreement, test = production["api_vs_offline"], production["test"]
        print(f"**API against the registered model offline:** largest score difference "
              f"{agreement['max_abs_score_difference']:.1e}, same flag on {agreement['same_flag']:,} of "
              f"{agreement['rows']:,} URLs\n")
        print(f"**Test set through the API:** PR-AUC {test['average_precision']:.4f}, precision "
              f"{test['precision']:.4f}, recall {test['recall']:.4f}\n")
    summary = REPORTS / "monitoring" / "monitoring_summary.csv"
    if summary.exists():
        print("| Batch | Inputs | Rejected share | Drifted columns | Alerts |\n|---|---|---|---|---|")
        with summary.open() as handle:
            for row in csv.DictReader(handle):
                print(f"| {row['batch']} | {row.get('inputs', '')} | {row.get('rejected_share', '')} | "
                      f"{row.get('drifted_columns_share', '')} | {row['alerts']} |")
    missing = [name for name in ("screenshots/_capture_report.json",) if not (REPORTS / name).exists()]
    if missing:
        print(f"\nNot produced: {', '.join(missing)}")


if __name__ == "__main__":
    main()
