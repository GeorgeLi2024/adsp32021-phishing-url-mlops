"""The four drift corruptions are seeded, pure, and do what they say."""

import pandas as pd

from phishing import config, corruptions


def clean_batch(n=20):
    """A small clean batch: half legitimate (www, root path), half phishing."""
    urls = [f"https://www.site{i}.com" if i % 2 == 0 else f"http://evil{i}.ru/login/{i}" for i in range(n)]
    return pd.DataFrame({"row_id": range(n), "url": urls, config.TARGET: [i % 2 for i in range(n)]})


def test_random_values_replaces_thirty_percent_with_long_random_strings():
    """30% of the rows get a 300 to 4,000 character string; the rest are untouched."""
    clean = clean_batch(20)
    corrupted = corruptions.random_values(clean)
    changed = corrupted["url"] != clean["url"]
    assert changed.sum() == 6
    assert corrupted.loc[changed, "url"].str.len().between(300, 4000).all()
    assert corrupted.loc[~changed, "url"].tolist() == clean.loc[~changed, "url"].tolist()


def test_corruptions_are_deterministic():
    """The same clean batch always gives the same corrupted batch (a rerun can verify the stored version)."""
    clean = clean_batch()
    for name, function in corruptions.SCENARIO_FUNCTIONS.items():
        pd.testing.assert_frame_equal(function(clean), function(clean), obj=name)


def test_swapped_columns_put_ids_where_urls_belong():
    """The url column now holds ids as text and the row_id column holds the URLs."""
    clean = clean_batch(4)
    swapped = corruptions.swapped_columns(clean)
    assert swapped["url"].tolist() == ["0", "1", "2", "3"]
    assert swapped["row_id"].tolist() == clean["url"].tolist()


def test_schema_change_renames_the_input_column_so_the_request_field_changes():
    """A client built from the changed batch sends `links`, which the API refuses."""
    clean = clean_batch(3)
    assert corruptions.request_body(clean)[0] == "urls"
    field, values = corruptions.request_body(corruptions.schema_change(clean))
    assert field == "links" and values == clean["url"].tolist()


def test_attacker_adaptation_gives_phishing_urls_the_legitimate_format():
    """Phishing rows become https://www.<host> (no path); legitimate rows are unchanged."""
    clean = clean_batch(6)
    adapted = corruptions.attacker_adaptation(clean)
    phishing = adapted[adapted[config.TARGET] == 1]
    assert phishing["url"].tolist() == ["https://www.evil1.ru", "https://www.evil3.ru", "https://www.evil5.ru"]
    legit = adapted[adapted[config.TARGET] == 0]
    assert legit["url"].tolist() == clean.loc[clean[config.TARGET] == 0, "url"].tolist()


def test_attacker_adaptation_drops_rows_that_become_identical():
    """Two phishing URLs on one host become the same URL; one row is kept so labels stay one-to-one."""
    clean = pd.DataFrame({"row_id": [0, 1], "url": ["http://evil.ru/a", "http://evil.ru/b"], config.TARGET: [1, 1]})
    assert len(corruptions.attacker_adaptation(clean)) == 1
