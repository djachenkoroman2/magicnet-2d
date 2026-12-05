#!/usr/bin/env python3
"""Normalize Label Studio YOLO exports before merging into the prepared dataset.

For each project directory under `--root`:

1. removes byte-identical duplicate images (keeps the first by sorted name);
2. removes junk helper files (schemes, CAD, GIS sidecars) from `images/`;
3. remaps class ids to the target class scheme by class NAME, rewriting
   `notes.json`, `classes.txt`, and every label file in place.

This exists because newer Label Studio exports use a 4-class scheme (no
`substation`) whose ids do not match the prepared 5-class dataset. The name
based remap is idempotent, so re-running is safe.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from magicnet_2d.energy_dataset import (  # noqa: E402
    EXPORT_JUNK_SUFFIXES,
    find_duplicate_images,
    normalize_export_classes,
    remove_duplicate_images,
    remove_export_junk,
)


def _project_dirs(source_root: Path) -> list[Path]:
    return sorted(path for path in source_root.iterdir() if path.is_dir())


def _find_junk_files(images_dir: Path) -> list[Path]:
    return [
        path for path in sorted(images_dir.iterdir())
        if path.is_file() and path.suffix.lower() in EXPORT_JUNK_SUFFIXES
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        default="data/raw_part3/extracted",
        help="Parent directory containing Label Studio YOLO export project directories.",
    )
    parser.add_argument(
        "--target-classes",
        default="data/energy_obj/classes.txt",
        help="Path to a classes.txt defining the target class scheme (one name per line).",
    )
    parser.add_argument("--dry-run", action="store_true", help="Show what would change without writing.")
    args = parser.parse_args()

    root = Path(args.root)
    if not root.is_dir():
        raise FileNotFoundError(f"Source root does not exist: {root}")

    target_classes_path = Path(args.target_classes)
    if not target_classes_path.is_file():
        raise FileNotFoundError(f"Target classes file does not exist: {target_classes_path}")
    target_classes = [
        line.strip()
        for line in target_classes_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    for project_dir in _project_dirs(root):
        images_dir = project_dir / "images"
        duplicates = find_duplicate_images(images_dir) if images_dir.is_dir() else []
        junk = _find_junk_files(images_dir) if images_dir.is_dir() else []
        print(f"== {project_dir.name}")
        if duplicates:
            print(f"  duplicate images to remove: {[path.name for path in duplicates]}")
        if junk:
            print(f"  junk files to remove: {[path.name for path in junk]}")

        if args.dry_run:
            print("  (dry-run) would remap classes to:", target_classes)
            continue

        if duplicates:
            remove_duplicate_images(images_dir)
        if junk:
            remove_export_junk(project_dir)

        summary = normalize_export_classes(project_dir, target_classes)
        print(f"  source classes: {summary['source_classes']}")
        print(f"  id_map: {summary['id_map']}")
        print(f"  changed label files: {summary['changed_files']}, rewritten rows: {summary['rewritten_rows']}")

    if args.dry_run:
        print("Dry run only; no files were written.")
    else:
        print(f"Done. Normalized exports under: {root.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
