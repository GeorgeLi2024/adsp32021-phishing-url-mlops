"""Data ingestion, versioning, cleaning and the train/validation/test split.

Versioning: clean base, change A, roll back, change B, with ONE table and ONE
loader, `load_version(table, version)`:

    urls v0   the clean base: every source row, URL and label as downloaded
    urls v1   change A: duplicates and over-long URLs removed, website groups and
              split added, model text = the raw URL            -> EDA v1, AutoML v1
    (roll back: load_version(urls, 0))
    urls v2   change B: the same cleaning and split, model text = the URL with
              scheme, leading www. and trailing slash removed  -> EDA v2, AutoML v2

Any version can be reloaded later (rolled back or forward) by its number.

Test isolation: the test rows are stored in the table like every other row, but no
function in this file selects them. `model_data` keeps only `config.MODEL_SPLITS`,
and the EDA works on its output. The test split is first read by phishing/validation.py
(checked by tools/check_isolation.py).
"""

import hashlib
import shutil
import urllib.request
import zipfile

import pandas as pd
import tldextract

from phishing import config
from phishing.features import FORMAT_FLAGS, normalize_url_text, url_features

# Offline Public Suffix List lookup (the snapshot bundled with the pinned tldextract
# release), so the same URL always maps to the same website group. Private suffixes
# such as blogspot.com count, so each hosted site is its own group.
_SUFFIX_LOOKUP = tldextract.TLDExtract(suffix_list_urls=(), cache_dir=None,
                                       include_psl_private_domains=True)


# =============================================================================
# 1. Ingestion
# =============================================================================

def sha256_of(path) -> str:
    """SHA-256 of a file, read in 1 MiB blocks."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def download_dataset() -> str:
    """Download the UCI archive once and check it is the expected file.

    An archive already in place (restored from the CI cache, or left by an earlier
    run) is not downloaded again, but its checksum is always verified.
    """
    config.RAW_ZIP.parent.mkdir(parents=True, exist_ok=True)
    if not config.RAW_ZIP.exists():
        partial = config.RAW_ZIP.with_suffix(".part")
        request = urllib.request.Request(config.DATA_URL, headers={"User-Agent": "adsp32021-mlops/1.0"})
        with urllib.request.urlopen(request, timeout=120) as response, open(partial, "wb") as handle:
            shutil.copyfileobj(response, handle)
        partial.replace(config.RAW_ZIP)    # a half-downloaded file never gets the final name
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
    from deltalake import CommitProperties, DeltaTable, write_deltalake  # imported here so the pure
    # cleaning functions below load without the Delta Lake package
    write_deltalake(str(table), frame.reset_index(drop=True), mode="overwrite", schema_mode="overwrite",
                    commit_properties=CommitProperties(custom_metadata={"description": description}))
    return DeltaTable(str(table)).version()


def latest_version(table) -> int:
    """Newest version number of a table, or -1 if it does not exist yet."""
    from deltalake import DeltaTable
    return DeltaTable(str(table)).version() if table.exists() else -1


def load_version(table, version: int) -> pd.DataFrame:
    """Read one version of a Delta table (time travel)."""
    from deltalake import DeltaTable
    return DeltaTable(str(table), version=version).to_pandas()


def table_history(table) -> list[dict]:
    """Every version of a table, oldest first, with its row count and description."""
    from deltalake import DeltaTable
    history = DeltaTable(str(table)).history()
    return [{"version": entry["version"], "rows": entry["operationMetrics"]["num_added_rows"],
             "description": entry.get("description", "")}
            for entry in sorted(history, key=lambda entry: entry["version"])]


def ensure_version(table, version: int, frame: pd.DataFrame, description: str) -> int:
    """Make sure `table` has `version` holding `frame`.

    If the version exists (a rerun of the pipeline on the same data folder), it must
    equal a fresh computation, otherwise the run stops. If it does not exist, it must
    be the next one in line, and is written.
    """
    latest = latest_version(table)
    if latest >= version:
        saved = load_version(table, version).reset_index(drop=True)
        pd.testing.assert_frame_equal(saved, frame.reset_index(drop=True), check_dtype=False)
        return version
    if latest != version - 1:
        raise ValueError(f"{table.name} is at version {latest}; version {version} cannot be written yet")
    return save_version(table, frame, description)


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


def with_model_text(prepared: pd.DataFrame, version: int) -> pd.DataFrame:
    """Add the `text` column the models read: the raw URL (version 1) or the URL with
    scheme, leading www. and trailing slash removed (version 2)."""
    frame = prepared.copy()
    if version == 1:
        frame["text"] = frame["url"]
    elif version == 2:
        frame["text"] = frame["url"].map(normalize_url_text)
    else:
        raise ValueError(f"No data version {version}; versions are {sorted(config.DATA_VERSIONS)}")
    return frame


def prepare_version(version: int) -> dict:
    """Roll back to the clean base (urls v0), apply the change of `version`, and store
    the result as that version. Returns the cleaning log."""
    raw = load_version(config.URLS_TABLE, config.RAW_DATA_VERSION)
    prepared, cleaning_log = prepare(raw)
    frame = with_model_text(prepared, version)
    ensure_version(config.URLS_TABLE, version, frame,
                   f"change {'AB'[version - 1]} from version {config.RAW_DATA_VERSION}: "
                   f"{config.DATA_VERSIONS[version]}; deduplicated, length <= {config.MAX_URL_LENGTH}, "
                   f"website groups, split")
    if version == 2:   # normalizing can make two different URLs identical text; count them
        cleaning_log["duplicate_texts_after_normalization"] = int(frame["text"].duplicated().sum())
    return cleaning_log


# =============================================================================
# 4. Modeling rows and EDA (the test split is never selected here)
# =============================================================================

def select_model_rows(frame: pd.DataFrame) -> pd.DataFrame:
    """Keep only the training and validation rows. This is the single place where the
    modeling code decides which rows it may see."""
    return frame[frame["split"].isin(config.MODEL_SPLITS)].reset_index(drop=True)


def model_data(version: int) -> pd.DataFrame:
    """Training and validation rows of one data version."""
    return select_model_rows(load_version(config.URLS_TABLE, version))


def eda_summary(model_rows: pd.DataFrame, version: int) -> dict:
    """Numbers shown in the EDA slide, for the rows `model_data` returns: class balance,
    text length, and how often the model text still carries a scheme, a `www.` prefix
    or a path, by class. On version 1 these are the format flags; on version 2 the
    first two are gone by construction, which is the point of that version."""
    text = model_rows["text"]
    flags = pd.DataFrame({
        "text_has_scheme": text.str.contains(r"^[a-zA-Z][a-zA-Z0-9+.\-]*://", regex=True),
        "text_has_www": text.str.contains(r"^(?:[a-zA-Z][a-zA-Z0-9+.\-]*://)?www\.", regex=True,
                                          case=False),
        "text_has_path": text.str.replace(r"^[a-zA-Z][a-zA-Z0-9+.\-]*://", "", regex=True)
                             .str.rstrip("/").str.contains("/", regex=False),
    }).astype(float)
    flags["text_length"] = text.str.len()
    flags[config.TARGET] = model_rows[config.TARGET].to_numpy()
    by_class = flags.groupby(config.TARGET)
    summary = {
        "data_version": version,
        "data_version_name": config.DATA_VERSIONS[version],
        "rows": len(model_rows),
        "phishing_share": float(model_rows[config.TARGET].mean()),
        "rows_per_split": model_rows["split"].value_counts().to_dict(),
        "phishing_share_per_split": model_rows.groupby("split")[config.TARGET].mean().round(4).to_dict(),
        "median_text_length_by_class": by_class["text_length"].median().to_dict(),
        "text_format_rate_by_class": by_class[["text_has_scheme", "text_has_www", "text_has_path"]]
            .mean().round(4).to_dict("index"),
    }
    # The three raw-URL format flags (https, www, root path) exist on the raw URL
    # whatever the model text is; they stay in the EDA because the baseline reads them.
    features = url_features(model_rows["url"])
    features[config.TARGET] = model_rows[config.TARGET].to_numpy()
    by_class_raw = features.groupby(config.TARGET)
    summary["median_url_length_by_class"] = by_class_raw["url_length"].median().to_dict()
    summary["format_flag_rate_by_class"] = by_class_raw[FORMAT_FLAGS].mean().round(4).to_dict("index")
    summary["share_with_all_three_flags_by_class"] = (
        by_class_raw[FORMAT_FLAGS].apply(lambda f: float(f.all(axis=1).mean())).round(4).to_dict())
    return summary
