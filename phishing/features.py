"""Numeric descriptions of a raw URL string.

These features are used in two places:
- the "URL format rules" baseline model (three yes/no format flags), and
- the monitoring reports, which compare the URLs the API receives with the URLs
  the model was validated on.
The main model does not use them; it reads the raw URL text directly.
"""

import ipaddress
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


def _host_and_path(url: str) -> tuple[str, str]:
    """Split a URL into host and path; text that is not a URL gives an empty host."""
    try:
        parts = urlsplit(url if "://" in url else "//" + url)
        return (parts.hostname or ""), parts.path
    except ValueError:  # e.g. an invalid IPv6 literal
        return "", ""


def _is_ip(host: str) -> bool:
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
