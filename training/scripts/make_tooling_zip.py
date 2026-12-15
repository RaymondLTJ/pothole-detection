"""Zip the tooling Colab needs, and nothing else.

The notebook expects `training/scripts` importable at the archive root. This keeps the upload small
and reproducible: no datasets, no weights, no tests, no caches, and no superseded notebooks.

Usage:

    python training/scripts/make_tooling_zip.py --output dist/colab_tooling.zip
"""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

EXCLUDE_DIRS = {"__pycache__", ".ipynb_checkpoints", "tests", "runs"}
EXCLUDE_FILES = {"dataset_sources.json", "balance.json"}
EXCLUDE_SUFFIXES = {".pyc", ".pyo"}
EXCLUDE_NAME_PARTS = ("yolov8", "yolo11")  # YOLO26 only (AGENTS.md)


def build_tooling_zip(root: Path, output: Path) -> dict:
    root = root.resolve()
    training = root / "training"
    if not (training / "scripts" / "common.py").is_file():
        raise FileNotFoundError(f"{root} does not look like the project root (no training/scripts).")

    entries: list[tuple[Path, str]] = []
    for path in training.rglob("*"):
        if not path.is_file():
            continue
        relative = path.relative_to(root)
        if any(part in EXCLUDE_DIRS for part in relative.parts):
            continue
        if path.name in EXCLUDE_FILES or path.suffix in EXCLUDE_SUFFIXES:
            continue
        if any(part in path.name.lower() for part in EXCLUDE_NAME_PARTS):
            continue
        entries.append((path, relative.as_posix()))

    agents = root / "AGENTS.md"
    if agents.is_file():
        entries.append((agents, "AGENTS.md"))

    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for path, name in sorted(entries, key=lambda item: item[1]):
            archive.write(path, name)

    return {
        "archive": str(output),
        "files": len(entries),
        "bytes": output.stat().st_size,
        "entries": [name for _, name in sorted(entries, key=lambda item: item[1])],
    }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."), help="Project root.")
    parser.add_argument("--output", type=Path, default=Path("dist/colab_tooling.zip"))
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    report = build_tooling_zip(args.root, args.output)
    print(f"wrote {report['archive']} ({report['bytes'] / 1024:.0f} KB, {report['files']} files)")
    for name in report["entries"]:
        print(f"  {name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
