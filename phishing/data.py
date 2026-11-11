"""Data ingestion, versioning, cleaning and the train/validation/test split.

Versioning follows one table and one loader: `load_version(table, version)`.
- urls v0 is the clean base: the source rows exactly as downloaded.
- urls v1 is the prepared data: duplicates and over-long URLs removed, target
  added, every row assigned to a website group and a split.
Any version can be reloaded later (rolled back or forward) by its number.
"""

import hashlib
import urllib.request
import zipfile

import pandas as pd
import tldextract
from deltalake import CommitProperties, DeltaTable, write_deltalake

from phishing import config
from phishing.features import FORMAT_FLAGS, url_features

# Offline Public Suffix List lookup (the snapshot bundled with the pinned tldextract
# release), so the same URL always maps to the same website group. Private suffixes
# such as blogspot.com count, so each hosted site is its own group.
_SUFFIX_LOOKUP = tldextract.TLDExtract(suffix_list_urls=(), cache_dir=None,
                                       include_psl_private_domains=True)


# =============================================================================
# 1. Ingestion
# =============================================================================

def sha256_of(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def download_dataset() -> str:
    """Download the UCI archive once and check it is the expected file."""
    config.RAW_ZIP.parent.mkdir(parents=True, exist_ok=True)
    if not config.RAW_ZIP.exists():
        urllib.request.urlretrieve(config.DATA_URL, config.RAW_ZIP)
    checksum = sha256_of(config.RAW_ZIP)
    if checksum != config.DATA_SHA256:
        raise ValueError(f"Unexpected dataset file {config.RAW_ZIP}: sha256 {checksum}")
    return checksum


def read_raw() -> pd.DataFrame:
    """The URL and label columns of the source CSV. No other source column is used."""
    with zipfile.ZipFile(config.RAW_ZIP) as archive:
        csv_name = next(name for name in archive.namelist() if name.endswith(".csv"))
        with archive.open(csv_name) as handle:
            raw = pd.read_csv(handle, usecols=[config.RAW_URL_COLUMN, config.RAW_LABEL_COLUMN])
    raw = raw.rename(columns={config.RAW_URL_COLUMN: "url", config.RAW_LABEL_COLUMN: "label"})
    raw.insert(0, "row_id", range(len(raw)))  # position in the source file
    return raw


# =============================================================================
# 2. Versioned storage (Delta Lake)
# =============================================================================

def save_version(table, frame: pd.DataFrame, description: str) -> int:
    """Write `frame` as the next version of `table` and return its version number.
    The description is stored in the Delta commit, so the history explains itself."""
    write_deltalake(str(table), frame.reset_index(drop=True), mode="overwrite", schema_mode="overwrite",
                    commit_properties=CommitProperties(custom_metadata={"description": description}))
    return DeltaTable(str(table)).version()


def latest_version(table) -> int:
    """Newest version number of a table, or -1 if it does not exist yet."""
    return DeltaTable(str(table)).version() if table.exists() else -1


def load_version(table, version: int) -> pd.DataFrame:
    """Read one version of a Delta table (time travel)."""
    return DeltaTable(str(table), version=version).to_pandas()


def table_history(table) -> list[dict]:
    """Every version of a table, oldest first, with its row count and description."""
    history = DeltaTable(str(table)).history()
    return [{"version": entry["version"], "rows": entry["operationMetrics"]["num_added_rows"],
             "description": entry.get("description", "")}
            for entry in sorted(history, key=lambda entry: entry["version"])]


# =============================================================================
# 3. Cleaning, website groups and the split
# =============================================================================

def website_group(url: str) -> str:
    """The registrable domain of a URL (e.g. example.co.uk), or its host when it has
    none (IP addresses, bare public suffixes)."""
    parts = _SUFFIX_LOOKUP(url)
    if parts.top_domain_under_public_suffix:
        return parts.top_domain_under_public_suffix.lower()
    host = url.split("://", 1)[-1].split("/", 1)[0].split("?", 1)[0].split("#", 1)[0]
    return host.rsplit("@", 1)[-1].split(":", 1)[0].lower() or url.lower()


def split_for(group: str) -> str:
    """Assign a website group to train, validation or test from a hash of its name."""
    bucket = int(hashlib.sha256(f"{config.SEED}:{group}".encode()).hexdigest(), 16) % 100
    return next(name for name, buckets in config.SPLIT_BUCKETS.items() if bucket in buckets)


def prepare(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Clean the raw rows and assign groups and splits. Returns the data and a log of
    every row removed and why."""
    log = {"raw_rows": len(raw)}

    # Exact duplicate URLs: keep the first copy (conflicting labels are counted first).
    labels_per_url = raw.groupby("url")["label"].nunique()
    log["urls_with_conflicting_labels"] = int((labels_per_url > 1).sum())
    duplicated = raw.duplicated("url", keep="first")
    log["duplicate_rows_removed"] = int(duplicated.sum())
    data = raw[~duplicated]

    # URLs longer than the API accepts are not used for training either.
    too_long = data["url"].str.len() > config.MAX_URL_LENGTH
    log["over_length_rows_removed"] = int(too_long.sum())
    data = data[~too_long].copy()

    data[config.TARGET] = 1 - data["label"]   # 1 = phishing
    data["group"] = data["url"].map(website_group)
    data["split"] = data["group"].map(split_for)
    log["prepared_rows"] = len(data)
    log["groups"] = int(data["group"].nunique())
    log["rows_per_split"] = data["split"].value_counts().to_dict()
    groups_in_splits = data.groupby("group")["split"].nunique()
    log["groups_in_more_than_one_split"] = int((groups_in_splits > 1).sum())
    if log["groups_in_more_than_one_split"]:
        raise ValueError("A website group crosses splits")
    return data[["row_id", "url", config.TARGET, "group", "split"]].reset_index(drop=True), log


def eda_summary(data: pd.DataFrame) -> dict:
    """Numbers shown in the EDA slide: class balance, URL length and format flags
    by class, per split."""
    features = url_features(data["url"])
    features[config.TARGET] = data[config.TARGET].to_numpy()
    by_class = features.groupby(config.TARGET)
    summary = {
        "rows": len(data),
        "phishing_share": float(data[config.TARGET].mean()),
        "rows_per_split": data["split"].value_counts().to_dict(),
        "phishing_share_per_split": data.groupby("split")[config.TARGET].mean().round(4).to_dict(),
        "median_url_length_by_class": by_class["url_length"].median().to_dict(),
        "format_flag_rate_by_class": by_class[FORMAT_FLAGS].mean().round(4).to_dict("index"),
        "share_with_all_three_flags_by_class":
            by_class[FORMAT_FLAGS].apply(lambda f: float(f.all(axis=1).mean())).round(4).to_dict(),
    }
    return summary


def model_data() -> pd.DataFrame:
    """Training and validation rows of the prepared version. Test rows are left out
    here; they are only read when the deployed API is validated."""
    data = load_version(config.URLS_TABLE, config.PREPARED_DATA_VERSION)
    return data[data["split"].isin(["train", "validation"])].reset_index(drop=True)
