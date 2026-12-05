#!/usr/bin/env python3
"""Full-frame sliding-window inference with a trained YOLO checkpoint.

The detector is trained on 1280x1280 tiles, but real orthophotos are ~10k x 10k.
This script tiles each source image with the same grid as the training tiler
(`grid_windows`, tile_size/stride), runs the model on every tile, maps the
predictions back to full-frame pixel coordinates, merges overlapping boxes with
class-wise NMS, and writes one normalized YOLO label per full image.

Optionally, when a `.jgw` world file is found (via --geo-root), a parallel
`<stem>_world.txt` is written with world coordinates of each box centre.

Output (per image `<stem>.txt`): `class_id cx cy w h conf`, all normalized to
the full-frame dimensions.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Sequence

import torch
from PIL import Image
from torchvision.ops import nms

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

Image.MAX_IMAGE_PIXELS = None

from magicnet_2d.tiling import grid_windows  # noqa: E402
from magicnet_2d.yolo_support import ensure_directories, find_project_root, prepare_ultralytics_environment  # noqa: E402

IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".webp"}


def _require_inference_runtime():
    try:
        from ultralytics import YOLO
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("Ultralytics is not installed. Run `uv sync --extra yolo --extra dev`.") from exc
    return YOLO


def _load_jgw(jgw_path: Path) -> tuple[float, float, float, float, float, float] | None:
    if not jgw_path.is_file():
        return None
    parts = jgw_path.read_text(encoding="utf-8").split()
    if len(parts) != 6:
        raise ValueError(f"Invalid .jgw world file (expected 6 numbers): {jgw_path}")
    a, d, b, e, c, f = (float(part) for part in parts)
    return a, d, b, e, c, f  # A, D, B, E, C, F


def _world_xy(affine, px: float, py: float) -> tuple[float, float]:
    a, d, b, e, c, f = affine
    return a * px + b * py + c, d * px + e * py + f


def infer_full_frame(model, image_path: Path, *, tile_size: int, stride: int, conf: float,
                     iou: float, device: str) -> list[tuple[int, float, float, float, float, float]]:
    """Return detections as (class_id, conf, x1, y1, x2, y2) in full-frame pixels."""
    image = Image.open(image_path).convert("RGB")
    width, height = image.size
    windows = grid_windows(width, height, tile_size, stride)

    detections: list[tuple[int, float, float, float, float, float]] = []
    for window in windows:
        tile = image.crop((window.x_min, window.y_min, window.x_max, window.y_max))
        results = model.predict(source=tile, conf=conf, device=device, verbose=False)
        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            continue
        xyxy = boxes.xyxy.cpu()
        cls = boxes.cls.cpu()
        confs = boxes.conf.cpu()
        for i in range(len(boxes)):
            x1, y1, x2, y2 = xyxy[i].tolist()
            detections.append(
                (
                    int(cls[i]),
                    float(confs[i]),
                    x1 + window.x_min,
                    y1 + window.y_min,
                    x2 + window.x_min,
                    y2 + window.y_min,
                )
            )

    # class-wise NMS on full-frame coordinates
    merged: list[tuple[int, float, float, float, float, float]] = []
    for class_id in sorted({d[0] for d in detections}):
        class_dets = [d for d in detections if d[0] == class_id]
        boxes_t = torch.tensor([d[2:6] for d in class_dets], dtype=torch.float32)
        scores_t = torch.tensor([d[1] for d in class_dets], dtype=torch.float32)
        keep = nms(boxes_t, scores_t, iou) if len(boxes_t) else []
        merged.extend(class_dets[i] for i in keep.tolist())
    merged.sort(key=lambda d: -d[1])
    return merged


def _write_yolo(detections, image_width: int, image_height: int) -> str:
    lines = []
    for class_id, conf, x1, y1, x2, y2 in detections:
        cx = (x1 + x2) / 2 / image_width
        cy = (y1 + y2) / 2 / image_height
        w = (x2 - x1) / image_width
        h = (y2 - y1) / image_height
        lines.append(f"{class_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f} {conf:.4f}")
    return "\n".join(lines) + ("\n" if lines else "")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="magicnet-yolo-infer-fullframe",
        description="Sliding-window full-frame inference with NMS merge for a YOLO checkpoint.",
    )
    parser.add_argument("--weights", required=True, help="Path to a YOLO checkpoint (.pt).")
    parser.add_argument("--source", required=True, help="Full-frame image or directory.")
    parser.add_argument("--output-dir", required=True, help="Directory for normalized YOLO labels.")
    parser.add_argument("--tile-size", type=int, default=1280, help="Tile edge length in pixels.")
    parser.add_argument("--stride", type=int, default=1024, help="Sliding-window stride in pixels.")
    parser.add_argument("--conf", type=float, default=0.15, help="Confidence threshold.")
    parser.add_argument("--iou", type=float, default=0.5, help="NMS IoU threshold for merging tiles.")
    parser.add_argument("--device", default="0", help="Inference device (`0` or `cpu`).")
    parser.add_argument("--geo-root", default=None, help="Directory with `.jgw` world files (optional).")
    args = parser.parse_args(argv)

    weights_path = Path(args.weights).resolve()
    if not weights_path.exists():
        raise FileNotFoundError(f"YOLO checkpoint does not exist: {weights_path}")
    source_path = Path(args.source).resolve()
    if not source_path.exists():
        raise FileNotFoundError(f"Inference source does not exist: {source_path}")

    if source_path.is_dir():
        images = sorted(p for p in source_path.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    else:
        images = [source_path]
    if not images:
        raise FileNotFoundError(f"No images found in source: {source_path}")

    output_dir = Path(args.output_dir).resolve()
    ensure_directories([output_dir])
    project_root = find_project_root(Path.cwd())
    prepare_ultralytics_environment(project_root)
    YOLO = _require_inference_runtime()
    model = YOLO(str(weights_path))

    geo_root = Path(args.geo_root).resolve() if args.geo_root else None
    for image_path in images:
        detections = infer_full_frame(
            model, image_path,
            tile_size=args.tile_size, stride=args.stride,
            conf=args.conf, iou=args.iou, device=args.device,
        )
        image = Image.open(image_path)
        width, height = image.size
        (output_dir / f"{image_path.stem}.txt").write_text(
            _write_yolo(detections, width, height), encoding="utf-8"
        )

        if geo_root is not None:
            affine = _load_jgw(geo_root / f"{image_path.stem}.jgw")
            if affine is not None:
                lines = []
                for class_id, conf, x1, y1, x2, y2 in detections:
                    wx, wy = _world_xy(affine, (x1 + x2) / 2, (y1 + y2) / 2)
                    lines.append(f"{class_id} {wx:.3f} {wy:.3f} {conf:.4f}")
                (output_dir / f"{image_path.stem}_world.txt").write_text(
                    "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8"
                )

        print(f"{image_path.name}: {len(detections)} detections")

    print(f"Labels written to: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
