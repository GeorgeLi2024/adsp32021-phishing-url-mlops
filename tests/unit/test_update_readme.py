"""The README result tables are generated from reports/, never typed."""

import importlib.util
from pathlib import Path

import pytest

from tests.unit.report_fixtures import make_reports

spec = importlib.util.spec_from_file_location("update_readme", Path(__file__).resolve().parents[2] / "tools" / "update_readme.py")
update_readme = importlib.util.module_from_spec(spec)
spec.loader.exec_module(update_readme)

TEMPLATE = ("# Title\n<!-- generated:headline start -->\nSTALE\n<!-- generated:headline end -->\n\n## Results\n"
            "<!-- generated:results start -->\nSTALE\n<!-- generated:results end -->\n")


@pytest.fixture()
def repo(tmp_path, monkeypatch):
    """A folder with synthetic reports and a README with the two generated blocks."""
    reports = make_reports(tmp_path)
    monkeypatch.setattr(update_readme, "ROOT", tmp_path)
    monkeypatch.setattr(update_readme, "REPORTS", reports)
    (tmp_path / "README.md").write_text(TEMPLATE)
    return tmp_path


def test_headline_and_results_come_from_the_report_files(repo, monkeypatch):
    """Both blocks are rewritten with numbers from the files, and the rest of the README is untouched."""
    monkeypatch.setattr("sys.argv", ["update_readme.py", "--run-url", "run 7"])
    update_readme.main()
    text = (repo / "README.md").read_text()
    assert text.startswith("# Title\n") and "## Results" in text and "STALE" not in text
    assert "registry version 2 (v1.1.0, xgboost on data version 2)" in text and "run 7" in text
    assert "0.9991" in text and "99.14%" in text                       # test PR-AUC and precision
    assert "| 1: raw URL text | lgbm | 40 | 612 s (budget 600 s) |" in text   # AutoML table row
    assert "10 of 11" in text and "20,153, 114, 47, 13,148" in text
    assert "the rule has 0 false alarms and recall 98.74%" in text and "raises 114 more false alarms" in text


def test_a_readme_without_the_blocks_is_refused(repo):
    """Silent no-ops would leave stale numbers; a missing marker is an error."""
    with pytest.raises(SystemExit):
        update_readme.replace_block("no markers here", "results", "x")
