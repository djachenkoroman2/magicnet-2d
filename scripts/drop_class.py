#!/usr/bin/env python3
"""Drop a class from the prepared flat YOLO dataset `data/energy_obj`.

Rewrites every label file (removing the dropped class id and reindexing the
higher ids down by one), then updates `classes.txt`, `metadata.json`, and
`README.md` in place. Images and geo files are untouched. Run with --dry-run
first to preview the change.

Example (remove substation, id 0):
    scripts/drop_class.py --class-id 0
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from magicnet_2d.energy_dataset import _render_readme_from_state  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", default="data/energy_obj", help="Prepared dataset root.")
    parser.add_argument("--class-id", type=int, required=True, help="Class id to drop (0-based).")
    parser.add_argument("--dry-run", action="store_true", help="Show the change without writing.")
    args = parser.parse_args()

    src = Path(args.src).resolve()
    classes_path = src / "classes.txt"
    classes = [line.strip() for line in classes_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    drop = args.class_id
    if not 0 <= drop < len(classes):
        raise ValueError(f"--class-id {drop} out of range for {len(classes)} classes: {classes}")

    new_classes = [name for i, name in enumerate(classes) if i != drop]
    remap = {i: (i if i < drop else i - 1) for i in range(len(classes)) if i != drop}

    dropped_boxes = 0
    split_totals: Counter[str] = Counter()
    for split in ("train", "val", "test"):
        labels_dir = src / "labels" / split
        if not labels_dir.is_dir():
            continue
        for label_path in sorted(labels_dir.glob("*.txt")):
            out_lines: list[str] = []
            for line in label_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                parts = line.split()
                class_id = int(float(parts[0]))
                if class_id == drop:
                    dropped_boxes += 1
                    split_totals[split] += 1
                    continue
                parts[0] = str(remap[class_id])
                out_lines.append(" ".join(parts))
            if not args.dry_run:
                label_path.write_text("\n".join(out_lines) + ("\n" if out_lines else ""), encoding="utf-8")

    print(f"Drop class {drop} ('{classes[drop]}') from {src}")
    print(f"  classes: {classes} -> {new_classes}")
    print(f"  remap: {remap}")
    print(f"  boxes to drop: {dropped_boxes} ({dict(split_totals)})")
    if args.dry_run:
        print("Dry run only; no files were written.")
        return 0

    (src / "classes.txt").write_text("\n".join(new_classes) + "\n", encoding="utf-8")

    metadata_path = src / "metadata.json"
    if metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        counts: Counter[int] = Counter()
        for split in ("train", "val", "test"):
            labels_dir = src / "labels" / split
            if not labels_dir.is_dir():
                continue
            for label_path in labels_dir.glob("*.txt"):
                for line in label_path.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        counts[int(float(line.split()[0]))] += 1
        metadata["classes"] = new_classes
        metadata["class_id_map"] = None
        metadata["categories"] = [
            {"id": i, "name": name, "annotations": counts.get(i, 0)}
            for i, name in enumerate(new_classes)
        ]
        metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

    (src / "README.md").write_text(_render_readme_from_state(src), encoding="utf-8")
    print(f"Done. Updated {src}: classes.txt, metadata.json, README.md, labels/*")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
