"""The repository-level checks run as tests too: isolation and documentation."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def run_tool(name):
    """Run one of the tools/ checks as CI does and return the finished process."""
    return subprocess.run([sys.executable, str(ROOT / "tools" / name)], capture_output=True, text=True)


def test_only_validation_names_the_test_split():
    """Test rows are used for the first time in phishing/validation.py, nowhere before."""
    result = run_tool("check_isolation.py")
    assert result.returncode == 0, result.stderr


def test_every_function_has_a_docstring():
    """Fully commented source code: zero definitions without a docstring."""
    result = run_tool("check_docstrings.py")
    assert result.returncode == 0, result.stderr
