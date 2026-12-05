#!/usr/bin/env python3
"""Prepare a 3-class variant of the tiled energy_obj dataset.

Merges `supports 10` and `supports 35` into a single `supports 10-35` class
(they are visually near-identical medium/high-voltage supports and the detector
confuses them), keeping `supports 0,4` and `transformer` unchanged:

  0 = supports 0,4   1 = supports 10-35   2 = transformer

Source is the 4-class dataset (substation already removed), so the id map is
0 -> 0, 1 -> 1, 2 -> 1, 3 -> 2. Images are hard-linked (same inode, no extra
disk) into a new dataset root.
"""
from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

# source (4-class) id -> target (3-class) id
REMAP = {0: 0, 1: 1, 2: 1, 3: 2}

TARGET_CLASSES = ("supports 0,4", "supports 10-35", "transformer")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--src", default="data/energy_obj_tiles_4cls", help="Source dataset root (4 classes)."
    )
    parser.add_argument(
        "--dst", default="data/energy_obj_tiles_3cls", help="Destination dataset root (3 classes)."
    )
    parser.add_argument(
        "--force", action="store_true", help="Remove the destination first (clean rebuild)."
    )
    args = parser.parse_args()

    src = Path(args.src).resolve()
    dst = Path(args.dst).resolve()
    splits = ("train", "val", "test")

    if args.force and dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)

    total_images = 0
    total_kept = 0
    total_merged = 0
    for split in splits:
        src_img = src / "images" / split
        src_lbl = src / "labels" / split
        if not src_img.exists() or not src_lbl.exists():
            raise FileNotFoundError(f"Missing split: {src}/{split}")

        dst_img = dst / "images" / split
        dst_lbl = dst / "labels" / split
        dst_img.mkdir(parents=True, exist_ok=True)
        dst_lbl.mkdir(parents=True, exist_ok=True)

        image_files = sorted(p for p in src_img.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"})
        kept = 0
        merged = 0
        for image_path in image_files:
            rel = image_path.relative_to(src_img)
            target_img = dst_img / rel
            target_img.parent.mkdir(parents=True, exist_ok=True)
            if not target_img.exists():
                os.link(image_path, target_img)

            label_path = src_lbl / rel.with_suffix(".txt")
            out_lines = []
            if label_path.exists():
                for line in label_path.read_text(encoding="utf-8").splitlines():
                    parts = line.split()
                    if not parts:
                        continue
                    src_cls = int(float(parts[0]))
                    dst_cls = REMAP[src_cls]
                    if dst_cls != src_cls:
                        merged += 1
                    parts[0] = str(dst_cls)
                    out_lines.append(" ".join(parts))
                    kept += 1
            (dst_lbl / rel.with_suffix(".txt")).write_text("\n".join(out_lines) + ("\n" if out_lines else ""), encoding="utf-8")

        total_images += len(image_files)
        total_kept += kept
        total_merged += merged
        print(f"{split}: images={len(image_files)}  kept={kept}  merged_into_10_35={merged}")

    (dst / "classes.txt").write_text("\n".join(TARGET_CLASSES) + "\n", encoding="utf-8")
    print(f"Total: images={total_images}  kept_boxes={total_kept}  merged_boxes={total_merged}")
    print(f"Done: {dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
