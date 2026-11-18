"""Semantic version rule of the model registry."""

import pytest

from phishing.semver import next_semver, parse_semver


def test_first_version_is_1_0_0():
    """An empty registry starts at 1.0.0."""
    assert next_semver([]) == "1.0.0"


def test_a_retrained_model_raises_minor():
    """MINOR: a different model behind the same schema; the first run gives 1.0.0 then 1.1.0."""
    assert next_semver(["1.0.0"]) == "1.1.0"
    assert next_semver(["1.0.0", "1.1.0"]) == "1.2.0"


def test_schema_change_raises_major_and_threshold_change_raises_patch():
    """MAJOR resets minor and patch; PATCH only raises patch."""
    assert next_semver(["1.4.2"], "major") == "2.0.0"
    assert next_semver(["1.4.2"], "patch") == "1.4.3"


def test_the_highest_version_counts_not_the_last():
    """Versions compare numerically: 1.10.0 is higher than 1.9.0."""
    assert next_semver(["1.10.0", "1.9.0"]) == "1.11.0"
    assert parse_semver("2.0.11") == (2, 0, 11)


def test_unknown_change_type_is_refused():
    """Only major, minor and patch exist."""
    with pytest.raises(ValueError):
        next_semver(["1.0.0"], "huge")
