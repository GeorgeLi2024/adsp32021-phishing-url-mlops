"""Small helpers for the JSON files the pipeline steps hand to each other.

Pipeline steps run as separate Airflow tasks (separate processes), so what one step
learns is written to a file and read by the next one. Writes go through a temporary
file and a rename, so a reader never sees a half-written file.
"""

import json
import os
from pathlib import Path


def read_json(path, default=None):
    """The parsed JSON file, or `default` when it does not exist yet."""
    path = Path(path)
    if not path.exists():
        return default
    return json.loads(path.read_text())


def write_json(path, value) -> None:
    """Write `value` as indented JSON, replacing the file atomically."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, default=float))
    temporary.replace(path)


def update_json(path, key, value) -> dict:
    """Set one top-level key of a JSON object file, keeping the other keys."""
    content = read_json(path, {})
    content[key] = value
    write_json(path, content)
    return content
