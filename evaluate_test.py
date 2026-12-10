"""Evaluate the trained model on the held-out test split and save artifacts.

Produces:
    results/test_metrics.json        overall + per-class P/R/mAP50/mAP50-95
    results/test_predictions/        annotated copies of the test images
    runs/<name>/confusion_matrix.png (already written by ultralytics)

Usage:
    .venv/bin/python evaluate_test.py
    .venv/bin/python evaluate_test.py --model runs/rubiks_yolo11/weights/best.pt --conf 0.25
"""

import argparse
import json
from pathlib import Path

import cv2
from ultralytics import YOLO

from config import ROOT

DATA = ROOT / "dataset_split" / "data.yaml"
RESULTS = ROOT / "results"


def newest_best() -> Path:
    cands = sorted((ROOT / "runs").glob("**/weights/best.pt"),
                   key=lambda p: p.stat().st_mtime, reverse=True)
    if not cands:
        raise SystemExit("no best.pt in runs/ - train first")
    return cands[0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=640)
    args = ap.parse_args()

    model_path = Path(args.model) if args.model else newest_best()
    if not model_path.is_absolute():
        model_path = ROOT / model_path
    model = YOLO(str(model_path))

    print(f"model: {model_path}")
    print(f"classes: {model.names}")

    metrics = model.val(data=str(DATA), split="test", imgsz=args.imgsz,
                        conf=args.conf, plots=True, verbose=False)

    names = model.names
    results = {
        "model": str(model_path.relative_to(ROOT)),
        "conf": args.conf,
        "imgsz": args.imgsz,
        "overall": {
            "precision": float(metrics.box.mp),
            "recall": float(metrics.box.mr),
            "mAP50": float(metrics.box.map50),
            "mAP50-95": float(metrics.box.map),
        },
        "per_class": {},
    }
    for i, name in names.items():
        results["per_class"][name] = {
            "precision": float(metrics.box.p[i]),
            "recall": float(metrics.box.r[i]),
            "mAP50": float(metrics.box.ap50[i]),
            "mAP50-95": float(metrics.box.ap[i]),
        }

    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "test_metrics.json").write_text(json.dumps(results, indent=2))

    print("\noverall:")
    for k, v in results["overall"].items():
        print(f"  {k:10s} {v:.4f}")
    print("per class:")
    for name, m in results["per_class"].items():
        print(f"  {name:16s} P={m['precision']:.3f} R={m['recall']:.3f} "
              f"mAP50={m['mAP50']:.3f} mAP50-95={m['mAP50-95']:.3f}")

    # Annotated test predictions, three per class.
    out_dir = RESULTS / "test_predictions"
    out_dir.mkdir(exist_ok=True)
    for img in sorted((ROOT / "dataset_split" / "images" / "test").iterdir()):
        res = model.predict(str(img), conf=args.conf, imgsz=args.imgsz,
                            verbose=False)[0]
        cv2.imwrite(str(out_dir / img.name), res.plot())

    print(f"\nmetrics: {RESULTS / 'test_metrics.json'}")
    print(f"predictions: {out_dir}")


if __name__ == "__main__":
    main()
