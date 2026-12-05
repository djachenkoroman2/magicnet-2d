#!/usr/bin/env python3
"""Oversample training chips that contain a given rare class.

Duplicates each train-split image whose label contains `--class-id` so the
detector sees the rare class more often. Extra copies are hard-linked (same
inode, no extra disk) under a `__os<i>` name suffix, with the label duplicated
identically. Only the train split is oversampled; val/test are copied verbatim
so evaluation stays clean and comparable.

Example (supports 35 in the 4-class dataset, 4 copies total):
    scripts/oversample_class.py --class-id 2 --factor 4
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _copy_verbatim(src_img: Path, src_lbl: Path, dst_img: Path, dst_lbl: Path) -> None:
    dst_img.mkdir(parents=True, exist_ok=True)
    dst_lbl.mkdir(parents=True, exist_ok=True)
    for image_path in sorted(p for p in src_img.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES):
        target_img = dst_img / image_path.name
        if not target_img.exists():
            os.link(image_path, target_img)
        label_path = src_lbl / image_path.with_suffix(".txt").name
        target_lbl = dst_lbl / image_path.with_suffix(".txt").name
        if label_path.exists():
            os.link(label_path, target_lbl)
        else:
            target_lbl.write_text("", encoding="utf-8")


def _label_has_class(label_path: Path, class_id: int) -> bool:
    for line in label_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        if int(float(line.split()[0])) == class_id:
            return True
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", default="data/energy_obj_tiles_4cls", help="Source dataset root.")
    parser.add_argument("--dst", default="data/energy_obj_tiles_4cls_os35", help="Oversampled dataset root.")
    parser.add_argument("--class-id", type=int, required=True, help="Class id to oversample (0-based).")
    parser.add_argument("--factor", type=int, default=4, help="Total copies per rare-class chip.")
    parser.add_argument("--force", action="store_true", help="Remove the destination first.")
    args = parser.parse_args()

    if args.factor < 2:
        raise ValueError("--factor must be >= 2.")

    src = Path(args.src).resolve()
    dst = Path(args.dst).resolve()

    if args.force and dst.exists():
        import shutil

        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)

    classes_txt = src / "classes.txt"
    if classes_txt.exists():
        os.link(classes_txt, dst / "classes.txt") if not (dst / "classes.txt").exists() else None

    splits = ("val", "test")
    for split in splits:
        _copy_verbatim(
            src / "images" / split,
            src / "labels" / split,
            dst / "images" / split,
            dst / "labels" / split,
        )

    train_img = src / "images" / "train"
    train_lbl = src / "labels" / "train"
    dst_img = dst / "images" / "train"
    dst_lbl = dst / "labels" / "train"
    dst_img.mkdir(parents=True, exist_ok=True)
    dst_lbl.mkdir(parents=True, exist_ok=True)

    rare_chips = 0
    extra = 0
    for image_path in sorted(p for p in train_img.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES):
        stem = image_path.stem
        label_path = train_lbl / f"{stem}.txt"
        target_img = dst_img / image_path.name
        if not target_img.exists():
            os.link(image_path, target_img)
        target_lbl = dst_lbl / f"{stem}.txt"
        if label_path.exists():
            os.link(label_path, target_lbl)
        else:
            target_lbl.write_text("", encoding="utf-8")

        if label_path.exists() and _label_has_class(label_path, args.class_id):
            rare_chips += 1
            for i in range(1, args.factor):
                dup_img = dst_img / f"{stem}__os{i}.jpg"
                dup_lbl = dst_lbl / f"{stem}__os{i}.txt"
                os.link(image_path, dup_img)
                os.link(label_path, dup_lbl)
                extra += 1

    total_train = sum(1 for p in dst_img.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    print(f"Rare-class chips (train, containing id {args.class_id}): {rare_chips}")
    print(f"Extra copies added (factor {args.factor}): {extra}")
    print(f"Train chips after oversampling: {total_train}")
    print(f"Done: {dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
