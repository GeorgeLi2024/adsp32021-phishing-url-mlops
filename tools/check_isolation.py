#!/usr/bin/env python3
"""Test-set isolation check: only the production validation may name the test split.

    python3 tools/check_isolation.py

The project's promise is that the test rows are not used for exploration, training,
model selection or the choice of the decision threshold, and are read for the first time
when the deployed API is validated. The code enforces it structurally: `data.model_data`
keeps only `config.MODEL_SPLITS`, and the name of the test split (the string "test", or
`config.TEST_SPLIT`) may appear only in

  - phishing/config.py     where it is defined, and
  - phishing/validation.py where the production validation reads the test rows.

This script fails if any other source file under phishing/, dags/, serving/ or scripts/, or
either of the two tools listed in SCANNED, refers to the test split. It parses the code instead of searching text, so comments and
docstrings that mention the word do not count. Standard library only.
"""

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCANNED = ["phishing", "dags", "serving", "scripts", "tools/capture_screenshots.py", "tools/export_mlflow.py"]
ALLOWED = {"phishing/config.py", "phishing/validation.py"}


def mentions_test_split(tree: ast.AST) -> list[int]:
    """Line numbers where the code uses the string "test" or the name TEST_SPLIT."""
    lines = []
    docstrings = {id(node.body[0].value) for node in ast.walk(tree)
                  if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                  and node.body and isinstance(node.body[0], ast.Expr)
                  and isinstance(node.body[0].value, ast.Constant)}
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and node.value == "test" and id(node) not in docstrings:
            lines.append(node.lineno)
        elif isinstance(node, ast.Name) and node.id == "TEST_SPLIT":
            lines.append(node.lineno)
        elif isinstance(node, ast.Attribute) and node.attr == "TEST_SPLIT":
            lines.append(node.lineno)
    return sorted(set(lines))


def python_files() -> list[Path]:
    """Every scanned source file."""
    files = []
    for entry in SCANNED:
        path = ROOT / entry
        files += sorted(path.rglob("*.py")) if path.is_dir() else [path]
    return [path for path in files if path.exists()]


def main() -> int:
    """Print every violation; return 1 if there is one."""
    violations = []
    for path in python_files():
        relative = path.relative_to(ROOT).as_posix()
        if relative in ALLOWED:
            continue
        for line in mentions_test_split(ast.parse(path.read_text(), filename=relative)):
            violations.append(f"{relative}:{line} refers to the test split")
    if violations:
        print("Test isolation broken:\n  " + "\n  ".join(violations), file=sys.stderr)
        return 1
    print(f"Test isolation holds: only {', '.join(sorted(ALLOWED))} name the test split "
          f"({len(python_files())} files checked).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
