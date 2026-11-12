"""The slide builder, run on a small synthetic set of report files and pictures."""

import importlib.util
import json
import zipfile
from pathlib import Path

import pytest
from pptx import Presentation

from tests.unit.report_fixtures import make_reports

spec = importlib.util.spec_from_file_location("build_slides", Path(__file__).resolve().parents[2] / "tools" / "build_slides.py")
build_slides = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build_slides)


@pytest.fixture()
def repo(tmp_path):
    """A repository folder holding the report files and pictures one pipeline run leaves."""
    make_reports(tmp_path)
    return tmp_path


def test_deck_has_the_18_slides_a_link_and_matching_properties(repo, tmp_path):
    """18 slides, a clickable repository link on the first and last, real app.xml values, no em dash."""
    out = tmp_path / "deck.pptx"
    assert build_slides.build(repo, out) == 18
    deck = Presentation(str(out))
    assert len(deck.slides) == 18
    links = [run.hyperlink.address for slide in deck.slides for shape in slide.shapes if shape.has_text_frame
             for paragraph in shape.text_frame.paragraphs for run in paragraph.runs if run.hyperlink.address]
    assert links.count(build_slides.REPO_URL) == 2
    with zipfile.ZipFile(out) as archive:
        app = archive.read("docProps/app.xml").decode()
    assert "<Slides>18</Slides>" in app and "Widescreen" in app and "<Words>0</Words>" not in app
    text = " ".join(run.text for slide in deck.slides for shape in slide.shapes if shape.has_text_frame
                    for paragraph in shape.text_frame.paragraphs for run in paragraph.runs)
    assert "—" not in text and "1.1.0" in text
    assert all(not slide.has_notes_slide for slide in deck.slides)


def test_numbers_on_the_slides_come_from_the_report_files(repo, tmp_path):
    """Change a number in the report and the deck changes with it: nothing is typed by hand."""
    path = repo / "reports" / "production_validation.json"
    report = json.loads(path.read_text())
    report["test"]["precision"] = 0.8765
    path.write_text(json.dumps(report))
    out = tmp_path / "deck.pptx"
    build_slides.build(repo, out)
    cells = " ".join(cell.text for slide in Presentation(str(out)).slides for shape in slide.shapes if shape.has_table
                     for row in shape.table.rows for cell in row.cells)
    assert "87.65%" in cells


def test_a_missing_screenshot_stops_the_build_and_is_named(repo, tmp_path):
    """No deck with holes: every missing input is listed."""
    (repo / "reports" / "screenshots" / "api_docs.png").rename(tmp_path / "moved.png")
    with pytest.raises(SystemExit) as stopped:
        build_slides.build(repo, tmp_path / "deck.pptx")
    assert "screenshots/api_docs.png" in str(stopped.value)
