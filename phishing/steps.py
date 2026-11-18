"""Command-line entry point for every pipeline step.

    python -m phishing.steps <step> [argument]

Each Airflow task runs exactly one step as one process (dags/*.py), so a person can run
the same step by hand with the same command. A step prints what it did and exits 0, or
raises and exits non-zero, which fails the Airflow task.

Training DAG steps (in order)
    ingest, version_raw, prepare_v1, eda_v1, automl_v1,
    prepare_v2, eda_v2, automl_v2, register, export
Production validation DAG steps
    val_reset, val_prepare_clean, val_send <batch>, val_release <batch>,
    val_compare, val_make <batch>, val_summarize
Monitoring DAG steps
    mon_health, mon_find, mon_run [batch], mon_raise
"""

import argparse
import sys
import time
from functools import partial

from phishing import config
from phishing.jsonio import update_json


# =============================================================================
# 1. Training steps
# =============================================================================

def ingest():
    """Download the UCI archive (first run only) and check its SHA-256."""
    from phishing import data
    print("dataset sha256", data.download_dataset())


def version_raw():
    """Register the source rows as urls version 0, the clean base."""
    from phishing import data
    raw = data.read_raw()
    data.ensure_version(config.URLS_TABLE, config.RAW_DATA_VERSION, raw,
                        f"clean base: {len(raw)} source rows, dataset sha256 {config.DATA_SHA256}")
    print(f"urls version 0: {len(raw):,} source rows")


def prepare(version: int):
    """Roll back to urls version 0, apply the change of `version`, save it as that version."""
    from phishing import data
    cleaning = data.prepare_version(version)
    report = config.REPORTS_DIR / "data_preparation.json"
    update_json(report, f"cleaning_v{version}", cleaning)
    update_json(report, "data_versions", {str(k): v for k, v in config.DATA_VERSIONS.items()})
    update_json(report, "versions", data.table_history(config.URLS_TABLE))
    print(f"urls version {version} ({config.DATA_VERSIONS[version]}): {cleaning['prepared_rows']:,} rows")


def eda(version: int):
    """EDA on the training and validation rows of one data version."""
    from phishing import data, figures
    summary = data.eda_summary(data.model_data(version), version)
    update_json(config.REPORTS_DIR / "data_preparation.json", f"eda_v{version}", summary)
    figures.eda_text_figure(summary, config.REPORTS_DIR / "figures" / f"eda_text_v{version}.png")
    if version == 1:   # the format flags the whole project is built around
        figures.eda_format_figure(summary, config.REPORTS_DIR / "figures" / "eda_format_flags.png")
    print(f"EDA v{version}: {summary['rows']:,} rows, phishing share {summary['phishing_share']:.3f}")


def automl(version: int):
    """FLAML search on one data version, tracked and registered in MLflow."""
    from phishing import automl as automl_module
    automl_module.run_automl(version)


def register():
    """Semantic versions and tags for the registered versions; the champion alias."""
    from phishing import registry
    registry.promote()


def export():
    """Export the champion for the API image and write the training reports."""
    from phishing import registry
    registry.export_champion()


# =============================================================================
# 2. Validation steps
# =============================================================================

def validation_step(name: str, batch: str | None):
    """Dispatch one `val_*` step to phishing/validation.py."""
    from phishing import validation
    if name == "val_reset":
        validation.reset_state()
    elif name == "val_prepare_clean":
        validation.prepare_clean_batch()
    elif name == "val_send":
        validation.send_batch(batch)
    elif name == "val_release":
        validation.release_labels(batch)
    elif name == "val_compare":
        validation.compare_with_baseline()
    elif name == "val_make":
        validation.make_batch(batch)
    elif name == "val_summarize":
        validation.summarize()


# =============================================================================
# 3. Monitoring steps
# =============================================================================

def monitoring_step(name: str, batch: str | None) -> int:
    """Dispatch one `mon_*` step to phishing/monitoring.py; returns the exit status."""
    from phishing import monitoring
    if name == "mon_health":
        monitoring.check_api_health()
    elif name == "mon_find":
        ready, done = monitoring.ready_batches(), monitoring.monitored_batches()
        print(f"ready batches {ready}; already checked {done}; new {[b for b in ready if b not in done]}")
    elif name == "mon_run":
        monitoring.run_checks(batch or None)
    elif name == "mon_raise":
        return monitoring.raise_alerts()
    return 0


# =============================================================================
# 4. Dispatch
# =============================================================================

SIMPLE_STEPS = {"ingest": ingest, "version_raw": version_raw, "register": register, "export": export,
                "prepare_v1": partial(prepare, 1), "prepare_v2": partial(prepare, 2),
                "eda_v1": partial(eda, 1), "eda_v2": partial(eda, 2),
                "automl_v1": partial(automl, 1), "automl_v2": partial(automl, 2)}
VALIDATION_STEPS = {"val_reset", "val_prepare_clean", "val_send", "val_release", "val_compare", "val_make",
                    "val_summarize"}
MONITORING_STEPS = {"mon_health", "mon_find", "mon_run", "mon_raise"}


def main(argv=None) -> int:
    """Run the named step; return its exit status."""
    parser = argparse.ArgumentParser(description="Run one pipeline step")
    parser.add_argument("step", choices=sorted(SIMPLE_STEPS) + sorted(VALIDATION_STEPS) + sorted(MONITORING_STEPS))
    parser.add_argument("batch", nargs="?", default=None, help="batch name for val_* and mon_run steps")
    args = parser.parse_args(argv)
    started = time.perf_counter()
    print(f"STEP {args.step} start", flush=True)

    status = 0
    if args.step in SIMPLE_STEPS:
        SIMPLE_STEPS[args.step]()
    elif args.step in VALIDATION_STEPS:
        validation_step(args.step, args.batch)
    else:
        status = monitoring_step(args.step, args.batch)
    print(f"STEP {args.step} {'ok' if status == 0 else 'FAILED'} in {time.perf_counter() - started:.1f}s", flush=True)
    return status


if __name__ == "__main__":
    sys.exit(main())
