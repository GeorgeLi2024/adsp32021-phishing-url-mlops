"""The four ways the clean test batch is corrupted to simulate drift.

Each function takes the clean batch (columns `row_id`, `url`, `phishing`) and returns a
corrupted copy. They are pure and seeded: the same clean batch always gives the same
copy, so a rerun can check the stored Delta version against a fresh computation.

    random_values        30% of URLs replaced by random strings of 300-4,000 characters
                         (out-of-bounds values)
    swapped_columns      the row-id and URL columns swapped, so ids arrive as URLs
    schema_change        the input column renamed, so the request field changes
    attacker_adaptation  phishing URLs rewritten to the https://www.<host> format that
                         legitimate URLs have (concept drift; labels are known)
"""

import string

import numpy as np
import pandas as pd

from phishing import config


def random_values(clean: pd.DataFrame) -> pd.DataFrame:
    """Replace 30% of the URLs with random character strings, 300 to 4,000 long."""
    rng = np.random.default_rng(config.SEED)
    batch = clean.copy()
    rows = rng.choice(len(batch), size=int(0.3 * len(batch)), replace=False)
    alphabet = np.array(list(string.ascii_letters + string.digits + string.punctuation))
    batch.loc[rows, "url"] = ["".join(rng.choice(alphabet, size=rng.integers(300, 4001)))
                              for _ in rows]
    return batch


def swapped_columns(clean: pd.DataFrame) -> pd.DataFrame:
    """Swap the row-id and URL columns: the `url` column now holds ids (as text)."""
    batch = clean.copy()
    batch["row_id"] = clean["url"].to_numpy()
    batch["url"] = clean["row_id"].astype(str).to_numpy()
    return batch


def schema_change(clean: pd.DataFrame) -> pd.DataFrame:
    """Rename the URL column, so the client sends a different field name."""
    return clean.rename(columns={"url": "link"})


def attacker_adaptation(clean: pd.DataFrame) -> pd.DataFrame:
    """Phishing URLs take the legitimate format: https, a www. host and no path."""
    batch = clean.copy()
    phishing = batch[config.TARGET] == 1
    hosts = batch.loc[phishing, "url"].str.extract(r"^[a-zA-Z]+://([^/?#]+)")[0]
    hosts = hosts.str.replace(r"^www\.", "", regex=True)
    batch.loc[phishing, "url"] = "https://www." + hosts
    # Rewriting can make two URLs identical; keep one so labels match one-to-one.
    return batch.dropna(subset=["url"]).drop_duplicates("url").reset_index(drop=True)


SCENARIO_FUNCTIONS = {"random_values": random_values, "swapped_columns": swapped_columns,
                      "schema_change": schema_change, "attacker_adaptation": attacker_adaptation}


def request_body(batch: pd.DataFrame) -> tuple[str, list[str]]:
    """Build the request the way the upstream client does: the second column of the
    batch holds the inputs, and its name (plural) is the JSON field. After
    `schema_change` the field is `links`, which the API refuses."""
    column = batch.columns[1]
    return column + "s", batch[column].astype(str).tolist()
