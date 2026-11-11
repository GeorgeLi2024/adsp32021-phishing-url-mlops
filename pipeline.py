"""Training pipeline, orchestrated with Prefect.

    python pipeline.py

Tasks, in order:
  1. ingest        download the UCI archive and check its SHA-256
  2. version_raw   save the source rows as urls version 0 (the clean base)
  3. prepare       clean, group by website, split 70/15/15, save as urls version 1, EDA
  4. train         train every candidate, track them in MLflow, pick the best
  5. register      give the registered version a semantic version and the champion alias
  6. export        copy the champion model to serving/model/ for the Docker image
"""

import json

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
from prefect import flow, get_run_logger, task

from phishing import config, data, registry, train

matplotlib.use("Agg")


@task(retries=2, retry_delay_seconds=30)  # the download can fail on a network error
def ingest() -> str:
    """Download the dataset (first run only) and return its checked SHA-256."""
    return data.download_dataset()


@task
def version_raw(dataset_sha256: str) -> int:
    """Register the source rows once as version 0; later runs reuse that version."""
    if config.URLS_TABLE.exists():
        return config.RAW_DATA_VERSION
    raw = data.read_raw()
    return data.save_version(config.URLS_TABLE, raw,
                             f"clean base: {len(raw)} source rows, dataset sha256 {dataset_sha256}")


@task
def prepare(raw_version: int) -> dict:
    """Roll back to the raw version, clean it and save the result as the next version."""
    raw = data.load_version(config.URLS_TABLE, raw_version)
    prepared, cleaning_log = data.prepare(raw)
    if data.latest_version(config.URLS_TABLE) < config.PREPARED_DATA_VERSION:
        data.save_version(config.URLS_TABLE, prepared,
                          f"prepared from version {raw_version}: deduplicated, "
                          f"length <= {config.MAX_URL_LENGTH}, website groups, split")
    # Later runs reuse the saved version; it must equal what was just recomputed.
    version = config.PREPARED_DATA_VERSION
    saved = data.load_version(config.URLS_TABLE, version)
    pd.testing.assert_frame_equal(saved, prepared, check_dtype=False)
    eda = data.eda_summary(prepared[prepared["split"] != "test"])  # EDA never looks at test rows
    config.REPORTS_DIR.mkdir(exist_ok=True)
    (config.REPORTS_DIR / "data_preparation.json").write_text(
        json.dumps({"cleaning": cleaning_log, "eda_train_validation": eda,
                    "versions": data.table_history(config.URLS_TABLE)}, indent=2, default=str))
    _eda_figure(eda)
    return {"raw": raw_version, "prepared": version}


def _eda_figure(eda: dict) -> None:
    """Share of URLs with each format flag, by class (training and validation rows)."""
    rates = eda["format_flag_rate_by_class"]
    flags = ["has_https", "has_www", "is_root_path"]
    figure, axis = plt.subplots(figsize=(6, 3.2))
    width = 0.38
    for offset, (label, name) in zip((-width / 2, width / 2), ((0, "legitimate"), (1, "phishing"))):
        axis.bar([i + offset for i in range(3)], [rates[label][flag] for flag in flags],
                 width, label=name, color="#2b6cb0" if label == 0 else "#c53030")
    axis.set_xticks(range(3), ["https://", "host starts www.", "no path"])
    axis.set_ylabel("share of URLs")
    axis.set_ylim(0, 1.22)                       # room for the legend above the bars
    axis.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    axis.legend(frameon=False, loc="upper center", ncol=2)
    axis.set_title("URL format flags by class")
    plt.tight_layout()
    (config.REPORTS_DIR / "figures").mkdir(parents=True, exist_ok=True)
    plt.savefig(config.REPORTS_DIR / "figures" / "eda_format_flags.png", dpi=150)
    plt.close()


@task
def train_models(data_versions: dict) -> dict:
    """Train and compare the candidates in MLflow; the best one is registered."""
    return train.train_and_select(data_versions)


@task
def register(selection: dict, data_versions: dict) -> dict:
    """Semantic version tag and champion alias for the newly registered version."""
    return registry.promote(selection, data_versions)


@task
def export() -> dict:
    """Copy the champion model into serving/model/ for the Docker image."""
    return registry.export_champion()


@flow(name="phishing-url-training-pipeline")
def training_pipeline() -> dict:
    """Run the six tasks in order and save a summary to reports/training_summary.json."""
    logger = get_run_logger()
    dataset_sha256 = ingest()
    raw_version = version_raw(dataset_sha256)
    data_versions = prepare(raw_version)
    selection = train_models(data_versions)
    logger.info("Selected %s (validation PR-AUC %.4f, threshold %.4f)",
                selection["selected_candidate"], selection["validation"]["average_precision"],
                selection["threshold"])
    registered = register(selection, data_versions)
    logger.info("Registered %s version %s as v%s, alias %s", registered["name"],
                registered["version"], registered["semver"], registered["alias"])
    served = export()
    summary = {"data_versions": data_versions, "registered": registered, "served": served,
               "selection": {k: v for k, v in selection.items() if k != "comparison"},
               "comparison": selection["comparison"]}
    (config.REPORTS_DIR / "training_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    training_pipeline()
