#!/usr/bin/env python3
"""Evaluate full-frame sliding-window predictions against full-frame GT.

Maps the 4-class source GT (supports 0,4/10/35 -> support, transformer ->
transformer) to the 2-class working scheme and computes per-class AP, mAP@0.5
and mAP@0.5:0.95 via the shared magicnet_2d.detection_metrics.average_precision.

This closes the loop on the end-to-end pipeline: full orthophoto -> tiled
detection -> merge -> full-frame metric, instead of the tile-level val used
during training.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from magicnet_2d.detection_metrics import GroundTruthBox, PredictionBox, average_precision  # noqa: E402

# 4-class source id -> 2-class working id (0,1,2 = supports -> 0 = support; 3 = transformer -> 1)
GT_REMAP = {0: 0, 1: 0, 2: 0, 3: 1}
CLASS_NAMES = ("support", "transformer")


def _load_gt(gt_dir: Path) -> list[GroundTruthBox]:
    ground_truths: list[GroundTruthBox] = []
    for label_path in sorted(gt_dir.glob("*.txt")):
        for line in label_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            parts = line.split()
            class_id = GT_REMAP[int(float(parts[0]))]
            cx, cy, w, h = (float(value) for value in parts[1:5])
            ground_truths.append(
                GroundTruthBox(label_path.stem, class_id, (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))
            )
    return ground_truths


def _load_predictions(pred_dir: Path) -> list[PredictionBox]:
    predictions: list[PredictionBox] = []
    for label_path in sorted(pred_dir.glob("*.txt")):
        if label_path.stem.endswith("_world"):
            continue
        for line in label_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            parts = line.split()
            class_id = int(float(parts[0]))
            cx, cy, w, h = (float(value) for value in parts[1:5])
            score = float(parts[5]) if len(parts) > 5 else 1.0
            predictions.append(
                PredictionBox(label_path.stem, class_id, score, (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))
            )
    return predictions


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gt", required=True, help="Directory with full-frame GT labels (4-class).")
    parser.add_argument("--pred", required=True, help="Directory with merged full-frame predictions.")
    args = parser.parse_args(argv)

    ground_truths = _load_gt(Path(args.gt))
    predictions = _load_predictions(Path(args.pred))

    print(f"GT boxes: {len(ground_truths)}, predictions: {len(predictions)}")
    for class_id, name in enumerate(CLASS_NAMES):
        ap50 = average_precision(ground_truths, predictions, class_id=class_id, iou_thr=0.5)
        ap_coco = _mean([
            average_precision(ground_truths, predictions, class_id=class_id, iou_thr=iou)
            for iou in _iou_range()
        ])
        print(f"{name}: AP@0.5={ap50:.4f}  AP@0.5:0.95={ap_coco:.4f}")

    mAP50 = _mean([average_precision(ground_truths, predictions, class_id=c, iou_thr=0.5) for c in range(2)])
    mAPcoco = _mean([
        _mean([average_precision(ground_truths, predictions, class_id=c, iou_thr=iou) for c in range(2)])
        for iou in _iou_range()
    ])
    print(f"mAP@0.5={mAP50:.4f}  mAP@0.5:0.95={mAPcoco:.4f}")
    return 0


def _iou_range() -> list[float]:
    return [round(0.5 + 0.05 * i, 2) for i in range(10)]


def _mean(values: list[float | None]) -> float:
    valid = [value for value in values if value is not None]
    return sum(valid) / len(valid) if valid else 0.0


if __name__ == "__main__":
    raise SystemExit(main())
