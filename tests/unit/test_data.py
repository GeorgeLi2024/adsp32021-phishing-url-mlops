"""Cleaning, website groups, the split and test isolation in data.py (no Delta Lake needed)."""

import pandas as pd
import pytest

from phishing import config, data


def raw_frame(rows):
    """A raw-style frame: row_id, url, label (source coding: 1 legitimate, 0 phishing)."""
    return pd.DataFrame({"row_id": range(len(rows)), "url": [r[0] for r in rows], "label": [r[1] for r in rows]})


def test_website_group_uses_the_registrable_domain():
    """Subdomains collapse to the registrable domain; private suffixes keep sites apart."""
    assert data.website_group("https://www.example.co.uk/a/b") == "example.co.uk"
    assert data.website_group("http://login.secure.example.com") == "example.com"
    assert data.website_group("http://alice.blogspot.com/x") == "alice.blogspot.com"
    assert data.website_group("http://192.168.0.7:8080/login") == "192.168.0.7"


def test_split_is_deterministic_and_covers_all_three_splits():
    """The same group always lands in the same split; a few hundred groups reach all three."""
    first = [data.split_for(f"site{i}.com") for i in range(500)]
    assert first == [data.split_for(f"site{i}.com") for i in range(500)]
    assert set(first) == {"train", "validation", "test"}
    assert 0.6 < first.count("train") / 500 < 0.8      # 70% in expectation


def test_prepare_removes_duplicates_and_long_urls_and_keeps_groups_together():
    """Defects of the source are counted and removed; the target is 1 for phishing."""
    rows = [("https://www.a.com", 1), ("https://www.a.com", 1), ("http://b.org/x", 0),
            ("http://c.net/" + "x" * config.MAX_URL_LENGTH, 0), ("https://www.a.com/other", 1)]
    prepared, log = data.prepare(raw_frame(rows))
    assert log["raw_rows"] == 5 and log["duplicate_rows_removed"] == 1 and log["over_length_rows_removed"] == 1
    assert log["urls_with_conflicting_labels"] == 0 and log["groups_in_more_than_one_split"] == 0
    assert len(prepared) == 3 and list(prepared.columns) == ["row_id", "url", "phishing", "group", "split"]
    assert prepared.loc[prepared["url"] == "http://b.org/x", "phishing"].item() == 1
    assert prepared.loc[prepared["group"] == "a.com", "split"].nunique() == 1


def test_model_text_by_data_version():
    """Version 1 keeps the raw URL; version 2 strips scheme, www and the trailing slash."""
    prepared = pd.DataFrame({"url": ["https://www.a.com/", "http://b.org/x"]})
    assert data.with_model_text(prepared, 1)["text"].tolist() == ["https://www.a.com/", "http://b.org/x"]
    assert data.with_model_text(prepared, 2)["text"].tolist() == ["a.com", "b.org/x"]
    with pytest.raises(ValueError):
        data.with_model_text(prepared, 3)


def test_model_rows_never_include_the_test_split():
    """Isolation: the only row selector used for modeling drops every test row."""
    frame = pd.DataFrame({"split": ["train", "validation", "test", "train", "test"], "x": range(5)})
    selected = data.select_model_rows(frame)
    assert selected["split"].tolist() == ["train", "validation", "train"]
    assert selected["x"].tolist() == [0, 1, 3]


def test_eda_summary_reports_class_balance_and_text_format():
    """On version 2 text there is no scheme and no www; on version 1 there is."""
    rows = pd.DataFrame({
        "url": ["https://www.a.com", "https://www.b.com", "http://evil.ru/login/x", "http://evil2.ru/y"],
        config.TARGET: [0, 0, 1, 1], "split": ["train", "train", "validation", "train"]})
    v1 = data.eda_summary(data.with_model_text(rows, 1), 1)
    v2 = data.eda_summary(data.with_model_text(rows, 2), 2)
    assert v1["phishing_share"] == 0.5 and v1["rows"] == 4
    assert v1["text_format_rate_by_class"][0]["text_has_scheme"] == 1.0
    assert v1["format_flag_rate_by_class"][0]["has_www"] == 1.0
    assert v2["text_format_rate_by_class"][0]["text_has_scheme"] == 0.0
    assert v2["text_format_rate_by_class"][0]["text_has_www"] == 0.0
    assert v2["text_format_rate_by_class"][1]["text_has_path"] == 1.0
