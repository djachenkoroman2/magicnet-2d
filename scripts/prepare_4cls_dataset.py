#!/usr/bin/env python3
"""Prepare a 4-class variant of the tiled energy_obj dataset (substation removed).

Drops class 0 (substation, 7 train boxes) and reindexes the remaining classes
1..4 -> 0..3, so:
  0 = supports 0,4  1 = supports 10  2 = supports 35  3 = transformer
Images are hard-linked (same inode, no extra disk) into a new dataset root.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

# source class id -> target class id (None = drop)
REMAP = {0: None, 1: 0, 2: 1, 3: 2, 4: 3}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--src", default="data/energy_obj_tiles", help="Source dataset root (5 classes)."
    )
    parser.add_argument(
        "--dst", default="data/energy_obj_tiles_4cls", help="Destination dataset root."
    )
    args = parser.parse_args()

    src = Path(args.src).resolve()
    dst = Path(args.dst).resolve()
    splits = ("train", "val", "test")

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
        dropped = 0
        kept = 0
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
                    dst_cls = REMAP.get(src_cls)
                    if dst_cls is None:
                        dropped += 1
                        continue
                    parts[0] = str(dst_cls)
                    out_lines.append(" ".join(parts))
                    kept += 1
            (dst_lbl / rel.with_suffix(".txt")).write_text("\n".join(out_lines) + ("\n" if out_lines else ""), encoding="utf-8")

        print(f"{split}: images={len(image_files)}  kept={kept}  dropped_substation={dropped}")

    print(f"Done: {dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
