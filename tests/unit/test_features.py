"""URL features and the text normalization of data version 2."""

import pytest

from phishing.features import FORMAT_FLAGS, MONITORED_FEATURES, format_flags, normalize_url_text, normalize_urls, url_features


def test_features_of_a_legitimate_home_page():
    """https, www and no path: all three format flags are set."""
    row = url_features(["https://www.example.com"]).iloc[0]
    assert row["has_https"] == 1 and row["has_www"] == 1 and row["is_root_path"] == 1
    assert row["is_ip_host"] == 0 and row["dot_count_host"] == 2


def test_features_of_a_phishing_looking_url():
    """http, no www, a path with digits: no format flag, digits counted."""
    row = url_features(["http://login-paypa1.example.ru/verify/1234.php"]).iloc[0]
    assert row["has_https"] == 0 and row["has_www"] == 0 and row["is_root_path"] == 0
    assert row["digit_count"] == 5 and row["path_length"] == len("/verify/1234.php")


def test_features_keep_the_input_order_and_columns():
    """One row per URL, in order, with exactly the monitored columns."""
    frame = url_features(["a", "https://www.b.com", "http://1.2.3.4/x"])
    assert list(frame.columns) == MONITORED_FEATURES and len(frame) == 3
    assert frame["is_ip_host"].tolist() == [0, 0, 1]


def test_random_text_does_not_crash_the_features():
    """Text that is not a URL (what the random_values corruption sends) still gets features."""
    frame = url_features(["}{[]" * 400, "[::1", ""])
    assert frame["url_length"].tolist() == [1600, 4, 0]


def test_format_flags_matrix_shape():
    """The baseline reads exactly the three flags."""
    matrix = format_flags(["https://www.example.com", "http://x.org/a"])
    assert matrix.shape == (2, len(FORMAT_FLAGS)) and matrix.tolist() == [[1, 1, 1], [0, 0, 0]]


@pytest.mark.parametrize("raw, expected", [
    ("https://www.Example.com", "Example.com"),
    ("http://example.com/", "example.com"),
    ("https://www.example.com/login/", "example.com/login"),
    ("ftp://files.example.com/a/b", "files.example.com/a/b"),
    ("example.com", "example.com"),
    ("  https://www.example.com//  ", "example.com"),
    ("https://wwwx.example.com", "wwwx.example.com"),
])
def test_normalization(raw, expected):
    """Scheme, a leading www. and trailing slashes go; everything else stays."""
    assert normalize_url_text(raw) == expected


def test_normalization_removes_the_format_artifact():
    """After version 2 normalization the https and www flags cannot be recovered from the text."""
    text = normalize_urls(["https://www.example.com", "http://example.com"])
    assert text == ["example.com", "example.com"]
