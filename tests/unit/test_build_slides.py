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
    """18 slides, a clickable repository link on the first and the last, real app.xml values, no em dash."""
    out = tmp_path / "deck.pptx"
    assert build_slides.build(repo, out) == 18
    deck = Presentation(str(out))
    assert len(deck.slides) == 18
    links = [run.hyperlink.address for slide in deck.slides for shape in slide.shapes if shape.has_text_frame
             for paragraph in shape.text_frame.paragraphs for run in paragraph.runs if run.hyperlink.address]
    links += [shape.click_action.hyperlink.address for slide in deck.slides for shape in slide.shapes
              if shape.click_action.hyperlink.address]
    assert links.count(build_slides.REPO_URL) == 2
    with zipfile.ZipFile(out) as archive:
        app = archive.read("docProps/app.xml").decode()
    assert "<Slides>18</Slides>" in app and "Widescreen" in app and "<Words>0</Words>" not in app
    text = " ".join(run.text for slide in deck.slides for shape in slide.shapes if shape.has_text_frame
                    for paragraph in shape.text_frame.paragraphs for run in paragraph.runs)
    assert "\u2014" not in text and "1.1.0" in text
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


def test_a_missing_screenshot_gets_a_placeholder_and_the_build_still_fails_by_name(repo, tmp_path):
    """One screenshot that did not render must not cost the whole deck, and must not pass silently."""
    (repo / "reports" / "screenshots" / "api_docs.png").rename(tmp_path / "moved.png")
    out = tmp_path / "deck.pptx"
    with pytest.raises(SystemExit) as stopped:
        build_slides.build(repo, out)
    assert "api_docs" in str(stopped.value)
    deck = Presentation(str(out))
    assert len(deck.slides) == 18
    text = " ".join(shape.text_frame.text for slide in deck.slides for shape in slide.shapes if shape.has_text_frame)
    assert "Screenshot not captured: api_docs" in text


def test_a_missing_report_file_stops_without_a_deck(repo, tmp_path):
    """Numbers come only from the run: with a report file gone, no deck is written."""
    (repo / "reports" / "production_validation.json").rename(tmp_path / "moved.json")
    out = tmp_path / "deck.pptx"
    with pytest.raises(SystemExit) as stopped:
        build_slides.build(repo, out)
    assert "reports/production_validation.json" in str(stopped.value)
    assert not out.exists()


def test_the_attacker_slide_reports_the_recall_alert_only_when_one_was_raised(repo, tmp_path):
    """The deck states what the run measured: no recall alert in alerts.json, none claimed."""
    out = tmp_path / "deck.pptx"
    build_slides.build(repo, out)
    text = " ".join(shape.text_frame.text for slide in Presentation(str(out)).slides for shape in slide.shapes if shape.has_text_frame)
    assert "The recall test passed on this batch, so it raises no alert." in text and "no recall test failed" in text
    alerts = repo / "reports" / "monitoring" / "alerts.json"
    found = json.loads(alerts.read_text()) + [{"batch": "attacker_adaptation", "check": "Recall metric: Greater or Equal 0.9", "description": "d"}]
    alerts.write_text(json.dumps(found))
    build_slides.build(repo, out)
    text = " ".join(shape.text_frame.text for slide in Presentation(str(out)).slides for shape in slide.shapes if shape.has_text_frame)
    assert "The recall test failed on this batch, so it raises an alert." in text and "the recall test failed" in text
