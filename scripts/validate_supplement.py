#!/usr/bin/env python3
"""Static validation that does not require datasets, checkpoints, or a GPU."""

from __future__ import annotations

import ast
import os
import sys
from pathlib import Path

try:
    import yaml
except ImportError:
    yaml = None


ROOT = Path(__file__).resolve().parents[1]
REQUIRED = [
    "README.md",
    "DATA_AND_CHECKPOINTS.md",
    "REPRODUCIBILITY.md",
    "requirements.txt",
    "environment.yml",
    "ffhq_sample_condition.py",
    "sample_condition_mri.py",
    "util/algo/sesd.py",
    "util/algo/utils.py",
]
FORBIDDEN_TEXT = (
    "/" + "root/",
    "/" + "Users/",
)


def main() -> int:
    failures: list[str] = []

    for relative in REQUIRED:
        if not (ROOT / relative).is_file():
            failures.append(f"missing required file: {relative}")

    text_suffixes = {".md", ".txt", ".yaml", ".yml", ".sh", ".py"}
    python_count = 0
    config_count = 0
    source_dirs = {"bkse", "configs", "data", "guided_diffusion", "licenses",
                   "models", "motionblur", "scripts", "util"}
    for folder, subdirs, names in os.walk(ROOT):
        directory = Path(folder)
        if directory == ROOT:
            subdirs[:] = sorted(name for name in subdirs if name in source_dirs)
        elif directory in (ROOT / "data", ROOT / "models"):
            subdirs.clear()
        else:
            subdirs[:] = sorted(name for name in subdirs
                                if name != "__pycache__" and not name.startswith("."))
        for name in sorted(names):
            path = directory / name
            suffix = path.suffix.lower()
            if suffix not in text_suffixes:
                continue
            relative = path.relative_to(ROOT)
            source = path.read_text(encoding="utf-8")
            for forbidden in FORBIDDEN_TEXT:
                if forbidden.lower() in source.lower():
                    failures.append(f"machine-specific path in {relative}: {forbidden}")
            try:
                if suffix == ".py":
                    python_count += 1
                    ast.parse(source, filename=str(path))
                elif suffix in (".yaml", ".yml"):
                    config_count += 1
                    if yaml is not None:
                        yaml.full_load(source)
            except (SyntaxError, ValueError, TypeError) as exc:
                failures.append(f"invalid syntax in {relative}: {exc}")
            except Exception as exc:
                failures.append(f"could not parse {relative}: {exc}")

    if failures:
        print("Supplement validation failed:")
        for failure in failures:
            print(f"  - {failure}")
        return 1

    print("Supplement validation passed.")
    print(f"Root: {ROOT}")
    print(f"Python files: {python_count}")
    print(f"Configuration files: {config_count}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
