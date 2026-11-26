#!/usr/bin/env python3
"""Build the final-project slide deck (PPTX) from the files a pipeline run wrote.

    python tools/build_slides.py <repository folder> <output.pptx>

Every measured result on the slides is read from reports/ (JSON and CSV written by the
Airflow DAGs); every picture is a figure or screenshot captured by the same run. Only
fixed settings from config.py (split shares, the 2,048-character limit, the precision target,
the monitored columns, the corruption share and the alert thresholds) are written in the text, so the deck matches the run it was built from. If a report file a
slide needs is missing, the script lists everything missing and stops. If only a
screenshot is missing (they depend on web pages rendering), the deck is still built with a
labelled placeholder where the picture belongs and the script then exits with an error
naming the pictures, so one slow page never costs a whole pipeline rerun. The 18 slides cover the repository link, problem and EDA, evaluation metric, system
architecture, experiment tracking, deployment and monitoring, drift analysis and
individual contribution.

Needs python-pptx and Pillow. Runs in the CI job after the screenshots are captured.
"""

import csv
import json
import math
import os
import re
import sys
import tempfile
import textwrap
import zipfile
from datetime import datetime
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.dml import MSO_LINE
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

REPO_URL = "https://github.com/GeorgeLi2024/adsp32021-phishing-url-mlops"
TOTAL_SLIDES = 18

NAVY = RGBColor(0x1A, 0x20, 0x2C)
GREY = RGBColor(0x4A, 0x55, 0x68)
LIGHT = RGBColor(0xED, 0xF2, 0xF7)
BLUE = RGBColor(0x2B, 0x6C, 0xB0)
RED = RGBColor(0xC5, 0x30, 0x30)
GREEN_FILL = RGBColor(0xEB, 0xF8, 0xF2)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
PALE = RGBColor(0xCB, 0xD5, 0xE0)


# =============================================================================
# 1. Reading the run's outputs
# =============================================================================

class Run:
    """Everything the deck needs from one pipeline run, loaded once.

    Missing files are collected, not raised one at a time, so a single run of this script
    names everything that is absent."""

    def __init__(self, repo: Path):
        """Load the reports under `repo`/reports."""
        self.repo = repo
        self.reports = repo / "reports"
        self.missing: list[str] = []
        self.missing_pictures: list[str] = []
        self.training = self.json("training_summary.json")
        self.automl = self.json("automl_summary.json")
        self.preparation = self.json("data_preparation.json")
        self.production = self.json("production_validation.json")
        self.alerts = self.json("monitoring/alerts.json")
        self.monitor_rows = self.csv("monitoring/monitoring_summary.csv")
        self.airflow_runs = self.json("airflow_runs.json", required=False) or []
        self.api_demo = self.text("api_demo.txt")

    def json(self, relative: str, required: bool = True):
        """A JSON file under reports/."""
        path = self.reports / relative
        if not path.exists():
            if required:
                self.missing.append(f"reports/{relative}")
            return None
        return json.loads(path.read_text())

    def text(self, relative: str) -> str:
        """A text file under reports/."""
        path = self.reports / relative
        if not path.exists():
            self.missing.append(f"reports/{relative}")
            return ""
        return path.read_text()

    def csv(self, relative: str) -> list[dict]:
        """A CSV file under reports/ as a list of rows."""
        path = self.reports / relative
        if not path.exists():
            self.missing.append(f"reports/{relative}")
            return []
        with path.open() as handle:
            return list(csv.DictReader(handle))

    def image(self, relative: str) -> Path:
        """Path of a picture under reports/. A missing screenshot is recorded as such (the deck
        gets a placeholder); any other missing picture is a missing input."""
        path = self.reports / relative
        if not path.exists():
            (self.missing_pictures if relative.startswith("screenshots/") else self.missing).append(f"reports/{relative}")
        return path


def pct(value, digits=1) -> str:
    """0.9914 -> '99.1%'."""
    return f"{100 * float(value):.{digits}f}%"


def number(row: dict, key: str, fmt) -> str:
    """Format a CSV cell, or a dash when the cell is empty."""
    value = row.get(key)
    return "-" if value in (None, "", "nan") else fmt(float(value))


# =============================================================================
# 2. Drawing helpers
# =============================================================================

class Deck:
    """A 16:9 presentation with the helpers every slide uses."""

    def __init__(self):
        """Create the presentation."""
        self.prs = Presentation()
        self.prs.slide_width, self.prs.slide_height = Inches(13.333), Inches(7.5)
        self.blank = self.prs.slide_layouts[6]
        self.words = 0
        self.scratch = Path(tempfile.mkdtemp(prefix="deck-"))   # pictures rearranged from screenshots

    def text_box(self, slide, left, top, width, height, paragraphs, size=16, color=GREY, bold=False,
                 align=PP_ALIGN.LEFT, font="Calibri", anchor=MSO_ANCHOR.TOP):
        """paragraphs: strings or (string, style dict) pairs. Returns the text box."""
        box = slide.shapes.add_textbox(left, top, width, height)
        frame = box.text_frame
        frame.word_wrap = True
        frame.vertical_anchor = anchor
        for index, item in enumerate(paragraphs):
            text, style = (item, {}) if isinstance(item, str) else item
            paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
            paragraph.alignment = style.get("align", align)
            paragraph.space_after = Pt(style.get("space", 6))
            run = paragraph.add_run()
            run.text = text
            run.font.size = Pt(style.get("size", size))
            run.font.bold = style.get("bold", bold)
            run.font.color.rgb = style.get("color", color)
            run.font.name = style.get("font", font)
            self.words += len(text.split())
        return box

    def slide(self, title, subtitle=None):
        """A content slide: blue band, title, optional subtitle, footer and slide number."""
        slide = self.prs.slides.add_slide(self.blank)
        band = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, self.prs.slide_width, Inches(0.12))
        band.fill.solid()
        band.fill.fore_color.rgb = BLUE
        band.line.fill.background()
        self.text_box(slide, Inches(0.6), Inches(0.3), Inches(12.1), Inches(0.8), [title], size=28,
                      color=NAVY, bold=True)
        if subtitle:
            self.text_box(slide, Inches(0.6), Inches(1.0), Inches(12.1), Inches(0.5), [subtitle], size=15)
        self.text_box(slide, Inches(11.6), Inches(7.0), Inches(1.4), Inches(0.35),
                      [f"{len(self.prs.slides)} / {TOTAL_SLIDES}"], size=11, align=PP_ALIGN.RIGHT)
        self.text_box(slide, Inches(0.6), Inches(7.0), Inches(8), Inches(0.35),
                      ["ADSP 32021 Final Project  |  Phishing URL detection  |  George Li"], size=11)
        return slide

    def picture(self, slide, path, left, top, max_width, max_height, border=True):
        """Place an image as large as fits in the box, keeping its aspect ratio. A missing image
        becomes a labelled placeholder; `Run.image` has already recorded it as missing."""
        if not Path(path).exists():
            holder = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, left, top, max_width, max_height)
            holder.fill.solid()
            holder.fill.fore_color.rgb = LIGHT
            holder.line.color.rgb = RED
            holder.text_frame.text = f"Screenshot not captured: {Path(path).stem}"
            holder.text_frame.paragraphs[0].runs[0].font.size = Pt(16)
            holder.text_frame.paragraphs[0].runs[0].font.color.rgb = RED
            return None
        with Image.open(path) as image:
            ratio = image.width / image.height
        width, height = max_width, int(max_width / ratio)
        if height > max_height:
            width, height = int(max_height * ratio), max_height
        shape = slide.shapes.add_picture(str(path), left, top, width=width, height=height)
        if border:
            shape.line.color.rgb = PALE
            shape.line.width = Pt(0.75)
        return shape

    def dashboard_panels(self, path, name):
        """The five panels of the Evidently dashboard screenshot laid out in two rows instead of
        three, so all of them fit a 16:9 slide at a readable size. The screenshot shows a 2 x 2
        grid of half-width panels above one full-width panel (precision and recall); the boxes
        below are fractions of that page. Row 1 of the result: rejected share, drifted columns,
        score drift; row 2: format flags, then precision and recall."""
        left, right = (0.0153, 0.4927), (0.5073, 0.9847)
        rows = [(0.1717, 0.4320), (0.4447, 0.7045), (0.7172, 0.9775)]
        boxes = [(left, rows[0]), (right, rows[0]), (left, rows[1]), (right, rows[1]), ((left[0], right[1]), rows[2])]
        with Image.open(path) as image:
            w, h = image.size
            panels = [image.convert("RGB").crop((int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h)))
                      for (x0, x1), (y0, y1) in boxes]
        gap = int((right[0] - left[1]) * w)   # the same white gap the page leaves between panels
        layout = [panels[:3], panels[3:]]
        width = max(sum(p.width for p in row) + gap * (len(row) - 1) for row in layout) + 2 * gap
        height = sum(max(p.height for p in row) for row in layout) + 3 * gap
        sheet = Image.new("RGB", (width, height), (255, 255, 255))
        y = gap
        for row in layout:
            x = gap
            for panel in row:
                sheet.paste(panel, (x, y))
                x += panel.width + gap
            y += max(p.height for p in row) + gap
        target = self.scratch / name
        sheet.save(target)
        return target

    def crop(self, path, box, name):
        """The part of a full-page screenshot inside box (left, top, right, bottom, as fractions
        of the page), so a projected slide shows that part large enough to read. A missing
        screenshot is passed through for `picture` to replace with its placeholder."""
        if not Path(path).exists():
            return path
        with Image.open(path) as image:
            w, h = image.size
            x0, y0, x1, y1 = box
            part = image.convert("RGB").crop((int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h)))
        target = self.scratch / name
        part.save(target)
        return target

    def caption(self, slide, left, top, width, text):
        """Small grey line under a picture."""
        self.text_box(slide, left, top, width, Inches(0.4), [text], size=11)

    def table(self, slide, left, top, width, rows, col_widths, size=13, height=0.36, bold_row=None):
        """A table with a navy header row and zebra rows."""
        shape = slide.shapes.add_table(len(rows), len(rows[0]), left, top, width, Inches(height * len(rows)))
        grid = shape.table
        for col, col_width in enumerate(col_widths):
            grid.columns[col].width = Inches(col_width)
        for r, row in enumerate(rows):
            for c, value in enumerate(row):
                cell = grid.cell(r, c)
                cell.text = str(value)
                self.words += len(str(value).split())
                cell.margin_left = cell.margin_right = Inches(0.06)
                cell.margin_top = cell.margin_bottom = Inches(0.03)
                paragraph = cell.text_frame.paragraphs[0]
                paragraph.font.size = Pt(size)
                paragraph.font.name = "Calibri"
                cell.fill.solid()
                if r == 0:
                    cell.fill.fore_color.rgb = NAVY
                    paragraph.font.color.rgb = WHITE
                    paragraph.font.bold = True
                else:
                    cell.fill.fore_color.rgb = WHITE if r % 2 else LIGHT
                    paragraph.font.color.rgb = NAVY
                    paragraph.font.bold = r == bold_row
        return grid

    def box(self, slide, left, top, width, height, title, lines, fill=LIGHT, size=12):
        """A rounded box with a bold title and grey lines, used in the diagrams."""
        shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
        shape.adjustments[0] = 0.08
        shape.fill.solid()
        shape.fill.fore_color.rgb = fill
        shape.line.color.rgb = BLUE
        shape.line.width = Pt(1.25)
        frame = shape.text_frame
        frame.word_wrap = True
        frame.margin_left = frame.margin_right = Inches(0.08)
        frame.vertical_anchor = MSO_ANCHOR.MIDDLE
        for index, (text, bold, color, font_size) in enumerate(
                [(title, True, NAVY, size + 2)] + [(line, False, GREY, size) for line in lines]):
            paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
            paragraph.alignment = PP_ALIGN.CENTER
            run = paragraph.add_run()
            run.text = text
            run.font.size, run.font.bold, run.font.color.rgb, run.font.name = Pt(font_size), bold, color, "Calibri"
            self.words += len(text.split())
        return shape

    def arrow(self, slide, x1, y1, x2, y2, dashed=False):
        """A straight arrow from (x1, y1) to (x2, y2)."""
        line = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, x1, y1, x2, y2)
        line.line.color.rgb = NAVY
        line.line.width = Pt(2)
        if dashed:
            line.line.dash_style = MSO_LINE.DASH
        outline = line.line._get_or_add_ln()
        outline.append(outline.makeelement("{http://schemas.openxmlformats.org/drawingml/2006/main}tailEnd",
                                           {"type": "triangle", "w": "med", "len": "med"}))
        return line

    def bullets(self, slide, left, top, width, height, items, size=16):
        """Headings (tuples) and bullet lines in one text box."""
        paragraphs = []
        for item in items:
            if isinstance(item, tuple):
                paragraphs.append((item[0], {"bold": True, "color": NAVY, "size": size + 2}))
            else:
                paragraphs.append(item)
        return self.text_box(slide, left, top, width, height, paragraphs, size=size)

    def link_box(self, slide, left, top, width, height):
        """The repository link as a clickable box."""
        shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
        shape.fill.solid()
        shape.fill.fore_color.rgb = LIGHT
        shape.line.color.rgb = BLUE
        frame = shape.text_frame
        frame.word_wrap = True
        frame.vertical_anchor = MSO_ANCHOR.MIDDLE
        for index, (text, size, bold) in enumerate([("Repository", 18, True), (REPO_URL, 13, False),
                                                    ("README: how to run and reproduce every step", 13, False)]):
            paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
            paragraph.alignment = PP_ALIGN.CENTER
            run = paragraph.add_run()
            run.text = text
            run.font.size, run.font.bold, run.font.name = Pt(size), bold, "Calibri"
            run.font.color.rgb = BLUE if text == REPO_URL else NAVY
            if text == REPO_URL:
                run.hyperlink.address = REPO_URL
            self.words += len(text.split())


# =============================================================================
# 3. The slides
# =============================================================================

BATCH_LABELS = {"clean_test": "Clean test (baseline)", "random_values": "Random out-of-bounds values (30%)",
                "swapped_columns": "Swapped id and URL columns", "schema_change": "Schema change (field renamed)",
                "attacker_adaptation": "Phishing copies the legitimate format"}


def slide_title(deck, run):
    """1. Title and repository link."""
    slide = deck.prs.slides.add_slide(deck.blank)
    background = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, deck.prs.slide_width, deck.prs.slide_height)
    background.fill.solid()
    background.fill.fore_color.rgb = NAVY
    background.line.fill.background()
    deck.text_box(slide, Inches(0.9), Inches(1.9), Inches(11.5), Inches(1.2), ["Phishing URL Detection"], size=48,
                  color=WHITE, bold=True)
    deck.text_box(slide, Inches(0.9), Inches(3.0), Inches(11.5), Inches(0.8),
                  ["An automated MLOps pipeline: Airflow, FLAML AutoML, MLflow, Docker + FastAPI, Evidently"],
                  size=22, color=PALE)
    deck.text_box(slide, Inches(0.9), Inches(4.3), Inches(11.5), Inches(0.95),
                  ["George Li", "ADSP 32021 MLOps and Inference Engineering, Final Project"],
                  size=18, color=RGBColor(0xE2, 0xE8, 0xF0))
    # A text hyperlink takes the theme's dark link colour, unreadable on navy, so the whole
    # box is the link and the URL keeps its light colour.
    link = deck.text_box(slide, Inches(0.9), Inches(5.25), Inches(11.5), Inches(0.5), [REPO_URL], size=18,
                         color=RGBColor(0x93, 0xC5, 0xFD))
    link.click_action.hyperlink.address = REPO_URL


def slide_problem(deck, run):
    """2. Problem statement."""
    cleaning = run.preparation["cleaning_v1"]
    slide = deck.slide("Problem statement", "Can a model flag phishing links from the URL alone, on websites it has never seen?")
    deck.bullets(slide, Inches(0.6), Inches(1.6), Inches(7.2), Inches(5.2), [
        ("Task",),
        "• Input: one raw URL string. Output: phishing probability and a yes/no flag.",
        "• The page is never opened and no precomputed features are used, so a link can be scored before anyone clicks it.",
        ("Constraints",),
        "• A flag feeds a warn or block list: a false alarm blocks a real website, so precision comes first.",
        "• New phishing sites appear on new domains: the test set holds only websites the model never saw.",
        "• Scores are needed in real time from an API, and failures in production have to be noticed.",
    ], size=17)
    deck.table(slide, Inches(8.2), Inches(1.9), Inches(4.5), [
        ["Dataset", "UCI PhiUSIIL, id 967 (Prasad and Chandra, 2024)"], ["Source rows", f"{cleaning['raw_rows']:,}"],
        ["Columns used", "URL, label"], ["Target", "phishing = 1 - label"], ["Licence", "CC BY 4.0"]], [1.7, 2.8], size=14)


def slide_eda(deck, run):
    """3. Data and EDA."""
    cleaning, eda = run.preparation["cleaning_v1"], run.preparation["eda_v1"]
    splits = cleaning["rows_per_split"]
    slide = deck.slide("Data and exploratory analysis",
                       "Exploration uses training and validation rows only; the test rows stay unseen until production validation")
    deck.table(slide, Inches(0.6), Inches(1.6), Inches(5.6), [
        ["Step", "Rows"], ["Source rows", f"{cleaning['raw_rows']:,}"],
        ["Exact duplicate URLs removed", f"{cleaning['duplicate_rows_removed']:,}"],
        ["URLs over 2,048 characters removed", f"{cleaning['over_length_rows_removed']:,}"],
        ["Prepared rows (urls v1)", f"{cleaning['prepared_rows']:,}"],
        ["Website groups (domain or IP)", f"{cleaning['groups']:,}"],
        ["Train / validation / test", f"{splits['train']:,} / {splits['validation']:,} / {splits['test']:,}"],
        ["Phishing share (train + validation)", pct(eda["phishing_share"])]], [3.7, 1.9], size=13)
    classes = {str(k): v for k, v in eda["median_url_length_by_class"].items()}
    deck.text_box(slide, Inches(0.6), Inches(4.7), Inches(5.6), Inches(2.2), [
        f"• Split by website, 70/15/15: {cleaning['groups_in_more_than_one_split']} groups cross splits.",
        f"• Median URL length: legitimate {classes['0']:.0f}, phishing {classes['1']:.0f} characters.",
        f"• URLs with conflicting labels: {cleaning['urls_with_conflicting_labels']}."], size=14)
    deck.picture(slide, run.image("figures/eda_format_flags.png"), Inches(6.6), Inches(1.6), Inches(6.2), Inches(3.4),
                 border=False)
    both = {str(k): v for k, v in eda["share_with_all_three_flags_by_class"].items()}
    deck.text_box(slide, Inches(6.6), Inches(5.1), Inches(6.2), Inches(1.8), [
        (f"Finding: {pct(both['0'])} of legitimate URLs are https://www.<domain> with no path, against "
         f"{pct(both['1'], 2)} of phishing URLs.", {"bold": True, "color": RED}),
        "A model could score well from this format alone. Data version 2 removes the scheme and www, "
        "and results are also reported on the URLs that have all three flags."], size=14)


def slide_metric(deck, run):
    """4. Evaluation metric and the threshold rule."""
    selection = run.training["selection"]
    val, threshold = selection["validation"], selection["threshold"]
    rule = selection["baselines"]["url_format_rules"]
    slide = deck.slide("Evaluation metric", "Chosen for the cost of a false alarm and for the class that matters")
    deck.bullets(slide, Inches(0.6), Inches(1.5), Inches(6.9), Inches(5.4), [
        ("Model selection: PR-AUC (average precision)",),
        "• How well phishing URLs are ranked above legitimate ones, over every threshold.",
        "• Computed on the phishing class: legitimate URLs scored below every phishing URL leave it unchanged, while they raise ROC-AUC.",
        ("Operating point: best recall at precision of at least 99%",),
        "• Of the thresholds whose validation precision is at least 99%, take those with the best recall and, "
        "among them, the highest one: the fewest false alarms for the same phishing caught.",
        "• Chosen on validation data only, stored with the registered model, never changed after test data.",
        ("Baselines beside the AutoML trials",),
        "• Majority class and a three-flag format model show how much the URL text adds.",
        f"• The three-flag rule has {rule['fp']} false alarms on validation, the champion {val['fp']:,}: the champion's gain "
        f"is recall ({pct(rule['recall'], 2)} to {pct(val['recall'], 2)}). The rule's perfect precision comes from this "
        "dataset, where every legitimate URL has the three flags.",
    ], size=13)
    deck.picture(slide, run.image("figures/validation_confusion_matrix.png"), Inches(7.9), Inches(1.5), Inches(5.0),
                 Inches(4.1), border=False)
    deck.caption(slide, Inches(7.9), Inches(5.75), Inches(5),
                 f"Champion on validation: PR-AUC {val['average_precision']:.4f}, precision {pct(val['precision'], 2)}, "
                 f"recall {pct(val['recall'], 2)}, threshold {threshold:.4f}")


def slide_architecture(deck, run):
    """5. System architecture: one diagram, training path and deployment path."""
    slide = deck.slide("System architecture", "Training path (top) and deployment and monitoring path (bottom), inside one docker compose stack")
    y1, y2, h, w = Inches(1.95), Inches(4.35), Inches(1.5), Inches(2.25)
    xs = [Inches(0.45 + i * 2.55) for i in range(5)]
    deck.text_box(slide, Inches(0.45), Inches(1.5), Inches(12), Inches(0.35),
                  ["Airflow DAG phishing_training (week 3)"], size=13, color=BLUE, bold=True)
    train_boxes = [("Ingest + version", ["UCI archive, SHA-256", "Delta Lake urls v0 (week 2)"]),
                   ("Prepare + EDA", ["v1 raw text, roll back,", "v2 scheme and www removed"]),
                   ("AutoML", ["FLAML: lrl2, lrl1,", "xgboost (week 4)"]),
                   ("MLflow tracking", ["every trial: hyperparameters,", "metrics; search logs, figures (week 3)"]),
                   ("Model registry", ["semver tags,", "alias champion"])]
    for x, (title, lines) in zip(xs, train_boxes):
        deck.box(slide, x, y1, w, h, title, lines)
    for x in xs[:-1]:
        deck.arrow(slide, x + w, y1 + h // 2, x + Inches(2.55), y1 + h // 2)
    deploy_boxes = [("Export + image", ["champion to serving/model,", "Docker image tagged semver"]),
                    ("API container", ["FastAPI: /predict, /health,", "logs every input (week 8)"]),
                    ("Validation DAG", ["sends clean + 4 corrupted", "test batches to the API"]),
                    ("Monitoring DAG", ["reads the API's prediction log", "every 5 min + per batch"]),
                    ("Dashboard + alerts", ["Evidently UI, red Airflow run,", "alerts.json (week 8)"])]
    for x, (title, lines) in zip(xs, deploy_boxes):
        deck.box(slide, x, y2, w, h, title, lines, fill=GREEN_FILL)
    for x in xs[:-1]:
        deck.arrow(slide, x + w, y2 + h // 2, x + Inches(2.55), y2 + h // 2)
    mid = (y1 + h + y2) // 2
    deck.arrow(slide, xs[4] + w // 2, y1 + h, xs[4] + w // 2, mid, dashed=True)
    deck.arrow(slide, xs[4] + w // 2, mid, xs[0] + w // 2, mid, dashed=True)
    deck.arrow(slide, xs[0] + w // 2, mid, xs[0] + w // 2, y2)
    deck.text_box(slide, xs[2], mid - Inches(0.36), Inches(2.6), Inches(0.3), ["champion model"], size=12, color=BLUE,
                  bold=True, align=PP_ALIGN.CENTER)
    deck.text_box(slide, Inches(0.45), Inches(6.1), Inches(12.4), Inches(0.8), [
        "GitHub Actions (week 1) runs scripts/run_all.sh, the same script and docker-compose.yml as on a "
        "laptop; the run's reports, screenshots and logs are its artifact, and this deck is built from them."], size=13)


def slide_data_versions(deck, run):
    """6. Data versions: clean base, change A, roll back, change B."""
    c1, c2 = run.preparation["cleaning_v1"], run.preparation["cleaning_v2"]
    a1, a2 = run.automl["1"], run.automl["2"]
    slide = deck.slide("Data versions: clean base, change A, roll back, change B",
                       "One Delta Lake table, one loader: load_version(urls, n)")
    y1, y2, h, w = Inches(1.9), Inches(4.2), Inches(1.5), Inches(2.9)
    deck.box(slide, Inches(0.5), y1, w, h, "urls v0: clean base", [f"{c1['raw_rows']:,} source rows,", "URL and label as downloaded"])
    deck.box(slide, Inches(4.7), y1, w, h, "urls v1: change A", [f"{c1['prepared_rows']:,} rows, text = raw URL", "dedupe, length check, split"])
    deck.box(slide, Inches(8.9), y1, w, h, "EDA v1 + AutoML v1",
             [f"winner {a1['estimator']}", f"validation PR-AUC {a1['validation']['average_precision']:.4f}"], fill=GREEN_FILL)
    deck.arrow(slide, Inches(0.5) + w, y1 + h // 2, Inches(4.7), y1 + h // 2)
    deck.arrow(slide, Inches(4.7) + w, y1 + h // 2, Inches(8.9), y1 + h // 2)
    deck.box(slide, Inches(4.7), y2, w, h, "urls v2: change B",
             [f"{c2['prepared_rows']:,} rows, text = URL without", "scheme, leading www., trailing /"])
    deck.box(slide, Inches(8.9), y2, w, h, "EDA v2 + AutoML v2",
             [f"winner {a2['estimator']}", f"validation PR-AUC {a2['validation']['average_precision']:.4f}"], fill=GREEN_FILL)
    deck.arrow(slide, Inches(0.5) + w // 2, y1 + h, Inches(0.5) + w // 2, y2 + h // 2)
    deck.arrow(slide, Inches(0.5) + w // 2, y2 + h // 2, Inches(4.7), y2 + h // 2)
    deck.arrow(slide, Inches(4.7) + w, y2 + h // 2, Inches(8.9), y2 + h // 2)
    deck.text_box(slide, Inches(0.5), y2 + h // 2 + Inches(0.05), Inches(1.6), Inches(0.5), ["roll back to v0"], size=12,
                  color=BLUE, bold=True)
    deck.text_box(slide, Inches(0.5), Inches(6.0), Inches(12.3), Inches(0.9), [
        "Both versions use the same website-grouped split, so their test rows are identical. Every MLflow run logs its data version, "
        "and each version's parent run also logs the feature version and settings hash. The model of version 2 includes the same normalization as a pipeline step, "
        "so the API always takes a raw URL."], size=13)


def slide_airflow(deck, run):
    """7. The Airflow training DAG."""
    runs = [r for r in run.airflow_runs if r["dag_id"] == "phishing_training"]
    slide = deck.slide("Orchestration: the training DAG in Airflow 3",
                       "phishing_training: ten tasks, each one pipeline step, triggered by scripts/run_all.sh")
    shot = run.image("screenshots/airflow_training_graph.png")
    # The graph's ten tasks sit in one thin row of the page, and the run's details in the
    # panel at its upper right; each is shown on its own so both can be read.
    deck.picture(slide, deck.crop(shot, (0.075, 0.495, 0.69, 0.56), "airflow_training_tasks.png"),
                 Inches(0.6), Inches(1.55), Inches(12.1), Inches(0.9))
    deck.picture(slide, deck.crop(shot, (0.715, 0.07, 0.995, 0.335), "airflow_training_run.png"),
                 Inches(0.6), Inches(2.55), Inches(5.6), Inches(3.85))
    state = f"run {runs[-1]['run_id']}: {runs[-1]['state']}" if runs else "run state in reports/airflow_runs.json"
    deck.caption(slide, Inches(0.6), Inches(6.5), Inches(5.6), f"Airflow UI: task graph and run details ({state})")
    deck.table(slide, Inches(6.6), Inches(2.55), Inches(6.3), [
        ["Task", "What it does"], ["ingest", "download + SHA-256"], ["version_raw", "urls v0"],
        ["prepare_v1, eda_v1", "change A, EDA"], ["automl_v1", "FLAML search"], ["rollback_and_prepare_v2", "back to v0, change B"],
        ["eda_v2, automl_v2", "EDA, FLAML search"], ["register", "semver, champion"], ["export", "model for the image"]],
               [3.0, 3.3], size=11, height=0.33)
    deck.text_box(slide, Inches(6.6), Inches(5.65), Inches(6.3), Inches(1.25),
                  ["• Airflow runs in its own environment; each task runs one step in a second Python environment, "
                   "so Airflow's pinned packages never conflict with the model's."], size=12)


def slide_mlflow_runs(deck, run):
    """8. Experiment tracking: algorithm selection."""
    slide = deck.slide("Experiment tracking: algorithm selection in MLflow",
                       "Every FLAML trial is a nested run: estimator, hyperparameters and validation PR-AUC")
    # The page's top rows across the full slide width: the filter, the sort and the first trials.
    shot = deck.crop(run.image("screenshots/mlflow_automl_runs.png"), (0.125, 0.035, 0.925, 0.395), "mlflow_automl_runs_top.png")
    deck.picture(slide, shot, Inches(0.6), Inches(1.5), Inches(12.1), Inches(2.95))
    deck.caption(slide, Inches(0.6), Inches(4.47), Inches(12.1),
                 "MLflow UI: experiment phishing-url-detection, trial runs sorted by validation PR-AUC (first rows)")
    rows = [["Data version", "Winner", "Trials", "PR-AUC"]]
    for version in ("1", "2"):
        summary = run.automl[version]
        rows.append([f"{version}: {summary['data_version_name']}", summary["estimator"], summary["automl_trials"],
                     f"{summary['validation']['average_precision']:.4f}"])
    deck.table(slide, Inches(0.6), Inches(4.95), Inches(4.6), rows, [2.2, 0.8, 0.65, 0.95], size=12)
    deck.picture(slide, run.image("figures/automl_trials.png"), Inches(5.45), Inches(4.95), Inches(3.9), Inches(1.95))
    searches = " and ".join(f"{run.automl[v]['automl_search_seconds']:.0f} s" for v in ("1", "2"))
    def best_per_estimator(version):
        """"lrl2 0.9988 (26), ..." for one data version, best estimator first."""
        rows = [c for c in run.training["comparison"]
                if c["kind"] == "automl_best_trial" and str(c["data_version"]) == version]
        rows.sort(key=lambda c: -c["val_pr_auc"])
        return ", ".join(f"{c['candidate'].removeprefix('automl_')} {c['val_pr_auc']:.4f} ({int(c['trials'])})"
                         for c in rows)
    tried = "; ".join(f"v{v}: {best_per_estimator(v)}" for v in ("1", "2"))
    deck.text_box(slide, Inches(9.55), Inches(4.9), Inches(3.4), Inches(2.0), [
        f"• FLAML budget {run.automl['1']['automl_time_budget_s']} s per data version; the searches took {searches}.",
        f"• Best PR-AUC per estimator (trials): {tried}.",
        "• Selection metric: validation PR-AUC; the test set is not used."], size=11)


def slide_registry(deck, run):
    """9. Model registry and semantic versions."""
    registered = run.training["registered"]
    served = run.training["served"]
    slide = deck.slide("Model registry and semantic versioning",
                       f"{registered['name']}: alias @{registered['alias']} = registry version {served['registry_version']} "
                       f"= v{served['semver']}")
    # Each page without MLflow's side menu: the versions table, then the champion's own header.
    deck.picture(slide, deck.crop(run.image("screenshots/mlflow_registry.png"), (0.195, 0.335, 0.87, 0.995),
                                  "mlflow_registry_versions.png"), Inches(0.6), Inches(1.55), Inches(7.0), Inches(3.6))
    deck.picture(slide, deck.crop(run.image("screenshots/mlflow_registry_version.png"), (0.195, 0.0, 1.0, 0.30),
                                  "mlflow_registry_champion.png"), Inches(0.6), Inches(5.25), Inches(7.0), Inches(1.65))
    rows = [["Registry", "Semver", "Data", "Estimator", "PR-AUC"]]
    for version in registered["versions"]:
        rows.append([version["registry_version"], version["semver"], version["data_version"], version["estimator"],
                     f"{version['val_average_precision']:.4f}"])
    deck.table(slide, Inches(7.9), Inches(1.6), Inches(5.0), rows, [0.9, 0.9, 0.7, 1.3, 1.2], size=12)
    deck.bullets(slide, Inches(7.9), Inches(2.9), Inches(5.0), Inches(4.0), [
        ("Versioning rule",),
        "• MAJOR: the API input schema changes.", "• MINOR: a retrained or different model.",
        "• PATCH: a threshold-only change.",
        ("Deployment",),
        f"• Champion rule: highest validation PR-AUC (here data version {served['data_version']}).",
        f"• The export step loads the alias and the image phishing-url-api:{served['semver']} is built from that export; "
        "moving the alias, then rerunning the export and the image build, changes what is deployed."],
        size=13)


def slide_deployment(deck, run):
    """10. The containerized API."""
    served = run.training["served"]
    slide = deck.slide("Containerized deployment: Docker + FastAPI",
                       f"Image phishing-url-api:{served['semver']} serving registry version {served['registry_version']}")
    # The top left of the docs page (title, the two endpoints, the /predict form) at a readable size.
    docs = deck.crop(run.image("screenshots/api_docs.png"), (0.0, 0.0, 0.55, 0.58), "api_docs_top.png")
    shot = deck.picture(slide, docs, Inches(0.6), Inches(1.55), Inches(6.0), Inches(4.9))
    below = shot.top + shot.height + Inches(0.1) if shot is not None else Inches(6.5)
    deck.caption(slide, Inches(0.6), below, Inches(6.0), "Interactive docs served by the running container (localhost:8000/docs), top of the page")
    deck.text_box(slide, Inches(6.8), Inches(1.55), Inches(6.2), Inches(5.3),
                  [(part, {"font": "Courier New", "size": 9, "color": NAVY, "space": 0})
                   for part in session_lines(run.api_demo, 79)], size=9)


def session_lines(text, width):
    """The captured terminal session as display lines. A JSON response is written again with a
    space after each comma and colon (same content), so a long line breaks between tokens and
    never inside a number or a field name."""
    lines = []
    for line in text.strip().splitlines():
        if line.lstrip().startswith("{"):
            try:
                line = json.dumps(json.loads(line), separators=(", ", ": "))
            except ValueError:
                pass
        lines += textwrap.wrap(line, width, subsequent_indent="  ", break_long_words=False,
                               break_on_hyphens=False) or [""]
    return lines


def slide_baseline(deck, run):
    """11. Baseline validation: the clean test set through the API."""
    production = run.production
    baseline, test, agreement = production["validation_baseline"], production["test"], production["api_vs_offline"]
    threshold = run.training["served"]["threshold"]
    subgroup_val = run.training["selection"]["format_flag_subgroup"]["average_precision"]
    clean_alerts = [a for a in run.alerts if a["batch"] == "clean_test"]
    slide = deck.slide("Baseline validation: the clean test set through the API",
                       f"{agreement['rows']:,} held-out URLs from websites never seen in training")
    deck.table(slide, Inches(0.6), Inches(1.6), Inches(6.4), [
        [f"Metric (threshold {threshold:.4f})", "Validation", "Test via API"],
        ["PR-AUC", f"{baseline['average_precision']:.4f}", f"{test['average_precision']:.4f}"],
        ["ROC-AUC", f"{baseline['roc_auc']:.4f}", f"{test['roc_auc']:.4f}"],
        ["Precision", pct(baseline["precision"], 2), pct(test["precision"], 2)],
        ["Recall", pct(baseline["recall"], 2), pct(test["recall"], 2)],
        ["False-positive rate", pct(baseline["false_positive_rate"], 2), pct(test["false_positive_rate"], 2)],
        ["PR-AUC, URLs with all 3 flags", f"{subgroup_val:.4f}", f"{production['test_format_flag_subgroup']['average_precision']:.4f}"]],
        [3.0, 1.7, 1.7], size=13)
    sent = production.get("sent", {}).get("clean_test", {})
    latency = (f"{sent['request_latency_p50_s'] * 1000:.0f} ms median, {sent['request_latency_p95_s'] * 1000:.0f} ms 95th "
               f"percentile per request of up to {math.ceil(sent['sent'] / sent['requests'])} URLs") if sent else "see production_validation.json"
    deck.text_box(slide, Inches(0.6), Inches(4.7), Inches(6.4), Inches(2.2), [
        f"• API against the registered model run offline: largest score difference {agreement['max_abs_score_difference']:.1e}, "
        f"same flag on {agreement['same_flag']:,} of {agreement['rows']:,} URLs.",
        f"• Real-time latency: {latency}.",
        f"• Monitoring on this batch: {len(clean_alerts)} alerts."], size=14)
    deck.picture(slide, run.image("figures/test_confusion_matrix.png"), Inches(7.5), Inches(1.6), Inches(5.3), Inches(4.4), border=False)


def slide_dashboard(deck, run):
    """12. The Evidently dashboard."""
    slide = deck.slide("Monitoring dashboard (Evidently)", "One snapshot per production batch, compared with the validation baseline")
    shot = run.image("screenshots/evidently_dashboard.png")
    width, height = Inches(12.1), Inches(4.6)
    if shot.exists():
        shot = deck.dashboard_panels(shot, "dashboard_panels.png")
        with Image.open(shot) as image:
            width = min(width, int(height * image.width / image.height))
    deck.picture(slide, shot, int((deck.prs.slide_width - width) / 2), Inches(1.45), width, height)
    deck.text_box(slide, Inches(0.6), Inches(6.12), Inches(12.1), Inches(0.85), [
        "• Checks: rejected inputs above 1%; drift of each URL feature and of the score (normed Wasserstein "
        "distance at or above 0.1); half or more of the 11 columns drifting.",
        "• Labelled batches: precision or recall more than 5 points below validation. Each failed check is an alert; "
        "snapshots carry the real run time."], size=12)


def recall_alerts(run) -> list[str]:
    """Names of the failed recall tests on the attacker batch, from alerts.json."""
    return [a["check"] for a in run.alerts if a["batch"] == "attacker_adaptation" and "recall" in a["check"].lower()]


def attacker_sentence(run) -> str:
    """What the attacker batch did to recall, read from the validation report and the alerts."""
    attacker, test = run.production["attacker_adaptation"], run.production["test"]
    drifted = round(float({r["batch"]: r for r in run.monitor_rows}["attacker_adaptation"]["drifted_columns_share"]) * 11)
    verdict = "the recall test failed" if recall_alerts(run) else "no recall test failed"
    phishing, legitimate = attacker["tp"] + attacker["fn"], attacker["tn"] + attacker["fp"]
    return (f"{drifted} of 11 monitored columns drift; recall is {pct(attacker['recall'])} against {pct(test['recall'])} "
            f"on the clean batch ({phishing:,} phishing and {legitimate:,} legitimate URLs remain), and {verdict}.")


def slide_corruptions(deck, run):
    """13. The four corrupted batches."""
    by_batch = {row["batch"]: row for row in run.monitor_rows}
    sent = run.production.get("sent", {})
    rows = [["Batch", "Inputs", "Rejected", "Drifted columns", "Score drift", "Precision", "Recall", "Alerts"]]
    for batch, label in BATCH_LABELS.items():
        row = by_batch[batch]
        rows.append([label, f"{int(float(row['inputs'])):,}", number(row, "rejected_share", pct),
                     number(row, "drifted_columns_share", lambda v: f"{round(v * 11)} of 11"),
                     number(row, "drift_score", lambda v: f"{v:.2f}"), number(row, "precision", pct),
                     number(row, "recall", pct), str(int(float(row["alerts"])))])
    slide = deck.slide("Drift simulation: four corrupted copies of the test batch",
                       "Each copy is made from version 0 of the batch table, saved as a new data version and sent to the API")
    deck.table(slide, Inches(0.6), Inches(1.6), Inches(12.1), rows, [3.6, 1.15, 1.15, 1.6, 1.2, 1.2, 1.1, 1.1], size=13, height=0.42)
    deck.text_box(slide, Inches(0.6), Inches(4.45), Inches(12.1), Inches(2.4), [
        "• Random values and swapped columns: most URL features and the score drift; random strings over 2,048 characters are also rejected by the API.",
        "• Schema change: every request is refused with HTTP 422, so the rejected share goes to 100%.",
        "• Phishing copying the legitimate format: " + attacker_sentence(run),
        "• Inputs sent per batch: " + ", ".join(f"{name} {value['sent']:,}" for name, value in sent.items())
        + " (after the rewrite, URLs that became identical are sent once)."],
        size=14)


def slide_drift_report(deck, run):
    """14. Drift report crop for random values."""
    row = {r["batch"]: r for r in run.monitor_rows}["random_values"]
    drifted = round(float(row["drifted_columns_share"]) * 11)
    slide = deck.slide("Drift analysis: out-of-bounds values", "Evidently drift report for the random_values batch")
    deck.picture(slide, run.image("screenshots/evidently_drift_random_values.png"), Inches(0.6), Inches(1.5), Inches(8.0), Inches(5.35))
    deck.bullets(slide, Inches(8.9), Inches(1.6), Inches(4.0), Inches(5.0), [
        ("What monitoring recorded for this batch",),
        f"• {drifted} of 11 monitored columns drifted.",
        f"• Share of inputs rejected by the API: {pct(row['rejected_share'])}.",
        f"• Score drift {float(row['drift_score']):.2f} against a threshold of 0.1.",
        f"• {int(float(row['alerts']))} failed checks, each one an alert."], size=14)


def slide_alerts(deck, run):
    """15. Alerts: the monitoring grid and the alerts table."""
    slide = deck.slide("Alerts: the monitoring DAG turns red on an anomaly",
                       "A scheduled run is green before any test traffic; a run with a failed check fails its last task")
    # The runs table only, without the DAG graph to its left.
    deck.picture(slide, deck.crop(run.image("screenshots/airflow_monitoring_runs.png"), (0.345, 0.255, 0.80, 0.945),
                                  "airflow_monitoring_runs_table.png"), Inches(0.6), Inches(1.55), Inches(6.6), Inches(4.9))
    deck.caption(slide, Inches(0.6), Inches(6.5), Inches(6.6), "Airflow UI: runs of phishing_monitoring")
    rows = [["Batch", "Alerts", "First failed check"]]
    for batch in BATCH_LABELS:
        names = [a["check"] for a in run.alerts if a["batch"] == batch]
        first = re.sub(r"^Value Drift for column ", "drift ", names[0]) if names else "none"
        rows.append([batch, len(names), first])
    deck.table(slide, Inches(7.4), Inches(1.6), Inches(5.5), rows, [1.7, 0.7, 3.1], size=11, height=0.5)
    deck.text_box(slide, Inches(7.4), Inches(4.75), Inches(5.5), Inches(2.1), [
        "• Three alert channels: the red Airflow run, reports/monitoring/alerts.json with an ALERT line in the task log, "
        "and a CI step that fails unless the clean batch has 0 alerts and every corrupted batch at least one."], size=13)


def slide_concept_drift(deck, run):
    """16. Concept drift: the attacker batch."""
    attacker, test = run.production["attacker_adaptation"], run.production["test"]
    rows = {r["batch"]: r for r in run.monitor_rows}
    slide = deck.slide("Concept drift: phishing that copies the legitimate format",
                       "Each URL looks legitimate, yet input drift shows and the labels reveal the damage")
    deck.picture(slide, run.image("screenshots/evidently_tests_attacker.png"), Inches(0.6), Inches(1.5), Inches(7.6), Inches(5.35))
    deck.bullets(slide, Inches(8.5), Inches(1.6), Inches(4.4), Inches(5.2), [
        ("From the inputs alone (no labels needed)",),
        f"• Drifted columns: {round(float(rows['attacker_adaptation']['drifted_columns_share']) * 11)} of 11; "
        f"score drift {float(rows['attacker_adaptation']['drift_score']):.2f}.",
        ("From the labels (released after scoring)",),
        f"• Recall: {pct(test['recall'])} on the clean batch, {pct(attacker['recall'])} on this one.",
        f"• Precision: {pct(test['precision'])} on the clean batch, {pct(attacker['precision'])} on this one.",
        "• " + ("The recall test failed on this batch, so it raises an alert." if recall_alerts(run)
                else "The recall test passed on this batch, so it raises no alert.")], size=14)


def slide_reproducibility(deck, run):
    """17. Reproducibility and limits."""
    # Outside Actions only GITHUB_RUN_ID is set (to name the run whose files built the deck), so
    # the run's address is written from this repository's own URL.
    run_id = os.environ.get("GITHUB_RUN_ID")
    ci = f"{REPO_URL}/actions/runs/{run_id}" if run_id else "the Actions tab of the repository"
    served = run.training["served"]
    slide = deck.slide("Reproducibility and limits", "The same compose file and script run in GitHub Actions and on a laptop")
    deck.bullets(slide, Inches(0.6), Inches(1.5), Inches(6.4), Inches(5.4), [
        ("One command",),
        "• ./scripts/run_all.sh builds the images, runs the Airflow DAGs, tests the API and checks the alerts.",
        f"• These slides were built from the files of {ci}.",
        ("What reproduces exactly",),
        "• Dataset checksum, splits, the two baseline models and the four corruptions.",
        ("What varies",),
        f"• AutoML picks its configuration partly by measured trial time, so a rerun can choose a slightly different one; "
        f"the registered model (v{served['semver']}) and its run id are the record."], size=14)
    deck.bullets(slide, Inches(7.4), Inches(1.5), Inches(5.5), Inches(5.4), [
        ("Limits and next steps",),
        "• Every legitimate URL here is a home page, so these scores need not carry over to real traffic; newer labelled URLs with paths are the next data.",
        "• The dataset has no timestamps, so drift over time is simulated with batches.",
        "• A failed recall test calls for retraining (not automated yet), released as a MINOR version."], size=14)


def slide_contribution(deck, run):
    """18. Individual contribution and repository link."""
    slide = deck.slide("Individual contribution and repository")
    deck.bullets(slide, Inches(0.6), Inches(1.5), Inches(7.3), Inches(5.4), [
        ("George Li (team of one): all engineering",),
        "• Data ingestion with checksum, Delta Lake versions, website-grouped split",
        "• Airflow DAGs: training, production validation, scheduled monitoring",
        "• FLAML AutoML, MLflow tracking, model registry with semantic versions",
        "• FastAPI service, Docker image, prediction logging",
        "• Evidently monitoring, dashboard, alerts and the four drift scenarios",
        "• docker compose stack, run_all.sh and the GitHub Actions workflow",
        "• Tests, README and slides"], size=16)
    deck.link_box(slide, Inches(7.6), Inches(2.0), Inches(5.3), Inches(2.6))


SLIDES = [slide_title, slide_problem, slide_eda, slide_metric, slide_architecture, slide_data_versions, slide_airflow,
          slide_mlflow_runs, slide_registry, slide_deployment, slide_baseline, slide_dashboard, slide_corruptions,
          slide_drift_report, slide_alerts, slide_concept_drift, slide_reproducibility, slide_contribution]


# =============================================================================
# 4. Saving: document properties that match the deck
# =============================================================================

def fix_app_properties(path: Path, slides: int, words: int) -> None:
    """python-pptx leaves the template's docProps/app.xml (0 slides, 4:3). Rewrite it with the deck's real values."""
    app = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
           '<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties" '
           'xmlns:vt="http://schemas.openxmlformats.org/officeDocument/2006/docPropsVTypes">'
           f'<TotalTime>0</TotalTime><Words>{words}</Words>'
           f'<PresentationFormat>Widescreen</PresentationFormat><Slides>{slides}</Slides><Notes>0</Notes>'
           '<HiddenSlides>0</HiddenSlides><MMClips>0</MMClips></Properties>')
    temporary = path.with_suffix(".tmp")
    with zipfile.ZipFile(path) as source, zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as target:
        for item in source.infolist():
            target.writestr(item, app.encode() if item.filename == "docProps/app.xml" else source.read(item.filename))
    temporary.replace(path)


def build(repo: Path, out: Path) -> int:
    """Build the deck; returns the number of slides. Raises if any input is missing."""
    run = Run(repo)
    deck = Deck()
    for make_slide in SLIDES:
        try:
            make_slide(deck, run)
        except (KeyError, TypeError, IndexError, AttributeError) as error:   # a report lacks a key: name the slide
            run.missing.append(f"{make_slide.__name__}: {type(error).__name__} {error}")
    if run.missing:
        raise SystemExit("The deck cannot be built, these inputs are missing or incomplete:\n  " + "\n  ".join(sorted(set(run.missing))))
    if len(deck.prs.slides) != TOTAL_SLIDES:
        raise SystemExit(f"Built {len(deck.prs.slides)} slides, expected {TOTAL_SLIDES}")
    props = deck.prs.core_properties
    props.title = "Phishing URL Detection: an MLOps pipeline"
    props.author = props.last_modified_by = "George Li"
    props.subject = "ADSP 32021 Final Project"
    props.comments = props.keywords = ""
    props.created = props.modified = datetime.now().replace(microsecond=0)
    props.revision = 1
    out.parent.mkdir(parents=True, exist_ok=True)
    deck.prs.save(out)
    fix_app_properties(out, len(deck.prs.slides), deck.words)
    print(f"wrote {out} ({len(deck.prs.slides)} slides)")
    if run.missing_pictures:
        names = ", ".join(sorted(set(run.missing_pictures)))
        print(f"::error title=Deck has placeholders::missing screenshots: {names}")
        raise SystemExit(f"The deck was written with a placeholder for each missing screenshot: {names}")
    return len(deck.prs.slides)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    build(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
