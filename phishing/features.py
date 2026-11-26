"""Numeric and text descriptions of a raw URL string.

These functions are used in three places:
- the "URL format rules" baseline model (three yes/no format flags),
- the monitoring reports, which compare the URLs the API receives with the URLs
  the model was validated on, and
- the text normalization of data version 2, which is also a step inside the
  version 2 model so the API can keep taking raw URLs.
This file imports nothing from the rest of the project, because the API image
carries it (a saved model refers to `normalize_urls` and `format_flags` by name).
"""

import ipaddress
import re
from urllib.parse import urlsplit

import numpy as np
import pandas as pd

# Columns watched for drift by the monitoring reports.
MONITORED_FEATURES = [
    "url_length", "host_length", "path_length", "digit_count", "special_char_count",
    "dot_count_host", "has_https", "has_www", "is_root_path", "is_ip_host",
]
# The three format flags shared by every legitimate URL in the dataset (see README, EDA).
FORMAT_FLAGS = ["has_https", "has_www", "is_root_path"]

_SCHEME = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.\-]*://")
_WWW = re.compile(r"^www\.", re.IGNORECASE)


def _host_and_path(url: str) -> tuple[str, str]:
    """Split a URL into host and path; text that is not a URL gives an empty host."""
    try:
        parts = urlsplit(url if "://" in url else "//" + url)
        return (parts.hostname or ""), parts.path
    except ValueError:  # e.g. an invalid IPv6 literal
        return "", ""


def _is_ip(host: str) -> bool:
    """True when the host is an IPv4 or IPv6 address instead of a domain name."""
    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        return False


def url_features(urls) -> pd.DataFrame:
    """One row of numeric features per URL (same order as the input)."""
    rows = []
    for url in urls:
        url = str(url)
        host, path = _host_and_path(url)
        rows.append({
            "url_length": len(url),
            "host_length": len(host),
            "path_length": len(path),
            "digit_count": sum(ch.isdigit() for ch in url),
            "special_char_count": sum(not ch.isalnum() for ch in url),
            "dot_count_host": host.count("."),
            "has_https": int(url.lower().startswith("https://")),
            "has_www": int(host.startswith("www.")),
            "is_root_path": int(path in ("", "/")),
            "is_ip_host": int(_is_ip(host)),
        })
    return pd.DataFrame(rows, columns=MONITORED_FEATURES)


def format_flags(urls) -> np.ndarray:
    """The three format flags as a matrix, used by the URL-format-rules baseline.

    Written as a plain module-level function so a scikit-learn FunctionTransformer
    that calls it can be saved and loaded with the model.
    """
    return url_features(urls)[FORMAT_FLAGS].to_numpy(dtype=float)


def normalize_url_text(url: str) -> str:
    """Data version 2 text: the scheme, a leading `www.` and trailing slashes removed.

    The EDA found that every legitimate URL in the dataset is `https://www.<domain>`
    with no path, while about 1% of phishing URLs are, so these three pieces of format
    alone almost separate the classes. Version
    2 removes the first two (and the trailing slash that marks a bare domain) so the
    model has to learn from the rest of the string.
    """
    text = _SCHEME.sub("", str(url).strip())
    text = _WWW.sub("", text)
    return text.rstrip("/")


def normalize_urls(urls) -> list[str]:
    """`normalize_url_text` over a sequence of URLs; the model step of data version 2."""
    return [normalize_url_text(url) for url in urls]
