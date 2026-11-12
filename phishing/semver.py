"""Semantic versions of registered models (MAJOR.MINOR.PATCH).

Rule (also in README and registry.py):
  MAJOR  the API input schema changes (a new or renamed request field)
  MINOR  a retrained or different model behind the same schema
  PATCH  only the decision threshold changes
"""

from phishing import config


def parse_semver(text: str) -> tuple[int, int, int]:
    """'1.2.0' -> (1, 2, 0)."""
    major, minor, patch = (int(part) for part in text.split("."))
    return major, minor, patch


def next_semver(existing: list[str], change: str = "minor") -> str:
    """The semantic version for the next registered model.

    `existing` holds the semantic versions already in the registry. With none, the
    first version is `config.FIRST_SEMVER`; otherwise the highest one is bumped by
    `change` ("major", "minor" or "patch"), lower parts reset to zero.
    """
    if not existing:
        return config.FIRST_SEMVER
    major, minor, patch = max(parse_semver(version) for version in existing)
    if change == "major":
        return f"{major + 1}.0.0"
    if change == "minor":
        return f"{major}.{minor + 1}.0"
    if change == "patch":
        return f"{major}.{minor}.{patch + 1}"
    raise ValueError(f"Unknown change type {change!r}")
