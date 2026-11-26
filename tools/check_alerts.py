#!/usr/bin/env python3
"""Anomaly verification: did the monitoring catch what it should, and only that?

    python3 tools/check_alerts.py [reports_dir]

Reads reports/monitoring/monitoring_summary.csv and alerts.json, written by the monitoring
DAG, and asserts the pattern the project is built to show:

  - the clean test batch raises ZERO alerts;
  - every corrupted batch raises AT LEAST ONE alert;
  - the schema change is caught by the rejected-share check (drift tests cannot see a
    refused schema). The attacker adaptation only needs an alert; the recall it reached
    is measured and printed beside the clean batch's recall, not required to fall.

Exit status 0 when all hold, 1 otherwise. In GitHub Actions each alert is printed as a
`::notice` line (GitHub shows at most 10 as annotations) and the result is a table in the job summary. The result is also written to
reports/monitoring/alert_check.txt. Standard library only.
"""

import csv
import json
import os
import sys
from pathlib import Path

CLEAN = "clean_test"
CORRUPTED = ["random_values", "swapped_columns", "schema_change", "attacker_adaptation"]
# Alerts a batch must include, besides "at least one": a word in the failed test's name.
MUST_INCLUDE = {"schema_change": "rejected"}


def load(reports: Path):
    """The per-batch alert counts and the alert list written by the monitoring DAG."""
    summary_file = reports / "monitoring" / "monitoring_summary.csv"
    alerts_file = reports / "monitoring" / "alerts.json"
    if not summary_file.exists() or not alerts_file.exists():
        sys.exit(f"Missing {summary_file} or {alerts_file}: the monitoring DAG wrote no results")
    with summary_file.open() as handle:
        rows = list(csv.DictReader(handle))
    counts = {row["batch"]: int(float(row["alerts"])) for row in rows}
    recalls = {row["batch"]: float(row["recall"]) for row in rows if row.get("recall") not in (None, "")}
    return counts, json.loads(alerts_file.read_text()), recalls


def evaluate(counts: dict, alerts: list[dict], recalls: dict | None = None) -> list[dict]:
    """One result row per batch: expectation, what was found, pass or fail, and for the
    attacker batch a note with the recall it measured."""
    recalls = recalls or {}
    rows = []
    for batch in [CLEAN, *CORRUPTED]:
        found = counts.get(batch)
        names = [a["check"] for a in alerts if a["batch"] == batch]
        if found is None:
            ok, expected = False, "zero alerts" if batch == CLEAN else "at least one alert"
            rows.append({"batch": batch, "expected": expected, "found": "batch not monitored", "ok": ok})
            continue
        if batch == CLEAN:
            ok, expected = found == 0 and not names, "zero alerts"
        else:
            required = MUST_INCLUDE.get(batch)
            ok = found >= 1 and (required is None or any(required in name.lower() for name in names))
            expected = "at least one alert" + (f", including a '{required}' test" if required else "")
        note = ""
        if batch == "attacker_adaptation" and batch in recalls and CLEAN in recalls:
            note = f"recall {recalls[batch]:.3f} on this batch, {recalls[CLEAN]:.3f} on the clean batch"
        rows.append({"batch": batch, "expected": expected, "found": f"{found} alert(s)", "ok": ok, "note": note})
    return rows


def report(rows: list[dict]) -> str:
    """The text written to alert_check.txt and printed."""
    lines = [f"{'batch':22s} {'result':6s} {'found':22s} expected"]
    for row in rows:
        lines.append(f"{row['batch']:22s} {'PASS' if row['ok'] else 'FAIL':6s} {row['found']:22s} {row['expected']}"
                     + (f" ({row['note']})" if row.get("note") else ""))
    return "\n".join(lines)


def publish_to_github(rows: list[dict], alerts: list[dict]) -> None:
    """A `::notice` line for every alert and a summary table, when running in GitHub Actions."""
    if os.environ.get("GITHUB_ACTIONS") != "true":
        return
    for alert in alerts:
        print(f"::notice title=ALERT {alert['batch']}::{alert['check']}: {alert['description']}")
    for row in rows:
        if not row["ok"]:
            print(f"::error title=Monitoring check failed for {row['batch']}::expected {row['expected']}, "
                  f"found {row['found']}")
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        table = ["### Monitoring alert assertions", "", "| Batch | Result | Found | Expected |", "|---|---|---|---|"]
        table += [f"| {r['batch']} | {'pass' if r['ok'] else '**FAIL**'} | {r['found']} | "
                  f"{r['expected']}{' (' + r['note'] + ')' if r.get('note') else ''} |" for r in rows]
        with open(summary, "a") as handle:
            handle.write("\n".join(table) + "\n\n")


def main() -> int:
    """Evaluate, print, publish; return the exit status."""
    reports = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "reports"
    counts, alerts, recalls = load(reports)
    rows = evaluate(counts, alerts, recalls)
    text = report(rows)
    print(text)
    (reports / "monitoring" / "alert_check.txt").write_text(text + "\n")
    publish_to_github(rows, alerts)
    if all(row["ok"] for row in rows):
        print("\nMonitoring behaved as designed: the clean batch is quiet and every corruption is caught.")
        return 0
    print("\nMonitoring did NOT behave as designed.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
