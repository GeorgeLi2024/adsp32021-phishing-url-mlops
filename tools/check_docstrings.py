#!/usr/bin/env python3
"""Documentation check: every module, class and function has a docstring.

    python3 tools/check_docstrings.py

Fails and lists the definitions without one. Methods whose names start and end with two
underscores (`__init__`, ...) are exempt. Covers the pipeline package, the DAGs, the API,
the scripts, the tools and the tests. Standard library only.
"""

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FOLDERS = ["phishing", "dags", "serving", "scripts", "tools", "tests"]


def missing_docstrings(path: Path) -> list[str]:
    """Names of the module, classes and functions in one file that lack a docstring."""
    tree = ast.parse(path.read_text(), filename=str(path))
    missing = []
    if not ast.get_docstring(tree):
        missing.append("module")
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.name.startswith("__") and node.name.endswith("__"):
                continue
            if not ast.get_docstring(node):
                missing.append(f"{node.name} (line {node.lineno})")
    return missing


def main() -> int:
    """Check every Python file; return 1 if any definition lacks a docstring."""
    files = [path for folder in FOLDERS for path in sorted((ROOT / folder).rglob("*.py"))]
    problems = {path.relative_to(ROOT).as_posix(): missing_docstrings(path) for path in files}
    problems = {name: missing for name, missing in problems.items() if missing}
    total = sum(len(missing) for missing in problems.values())
    if problems:
        for name, missing in problems.items():
            print(f"{name}: {', '.join(missing)}", file=sys.stderr)
        print(f"{total} definition(s) without a docstring", file=sys.stderr)
        return 1
    print(f"Every module, class and function in {len(files)} files has a docstring (0 missing).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
