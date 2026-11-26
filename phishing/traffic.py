"""Append live API records to system-timed operational monitoring windows."""

import fcntl
import json
import os
import re
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

_WINDOW_FILE = re.compile(r"^live-(\d{8}T\d{4}Z)\.jsonl$")


def _window_start(now: datetime) -> datetime:
    """Return the start of the UTC five-minute window containing `now`."""
    current = now.astimezone(timezone.utc)
    return current.replace(minute=(current.minute // 5) * 5, second=0, microsecond=0)


def _window_name(start: datetime) -> str:
    """The provider-independent name shared by one file and its monitored batch."""
    return f"live-{start.strftime('%Y%m%dT%H%MZ')}"


def _window_time(path: Path) -> datetime | None:
    """Parse an operational filename, ignoring unrelated or malformed files."""
    match = _WINDOW_FILE.fullmatch(path.name)
    if match is None:
        return None
    try:
        return datetime.strptime(match.group(1), "%Y%m%dT%H%MZ").replace(tzinfo=timezone.utc)
    except ValueError:
        return None


@contextmanager
def _locked_directory(directory: Path) -> Iterator[None]:
    """Open the per-directory advisory lock used by both readers and writers."""
    directory.mkdir(parents=True, exist_ok=True)
    lock = (directory / ".lock").open("a")
    try:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        yield
    finally:
        lock.close()


def append_operational_records(directory: Path, records: list[dict]) -> Path | None:
    """Append records once to the system-selected window under its directory lock."""
    if not records:
        return None
    root = Path(directory)
    with _locked_directory(root):
        window = _window_start(datetime.now(timezone.utc))
        name = _window_name(window)
        path = root / f"{name}.jsonl"
        lines = "".join(
            json.dumps({**record, "batch": name, "window": name}, separators=(",", ":")) + "\n"
            for record in records
        )
        descriptor = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o640)
        output = None
        try:
            output = os.fdopen(descriptor, "a")
            output.write(lines)
            output.flush()
            os.fsync(output.fileno())
        finally:
            if output is None:
                os.close(descriptor)
            else:
                output.close()
        return path


def closed_window_logs(directory: Path) -> list[Path]:
    """List complete earlier operational windows in chronological order."""
    root = Path(directory)
    if not root.is_dir():
        return []
    with _locked_directory(root):
        current = _window_start(datetime.now(timezone.utc))
        found = [
            (window, path)
            for path in root.glob("live-*.jsonl")
            if (window := _window_time(path)) is not None and window < current
        ]
        return [path for _, path in sorted(found, key=lambda entry: entry[0])]
