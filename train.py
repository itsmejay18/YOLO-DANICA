"""Train YOLOv8n on the dataset (CPU-friendly defaults).

Usage:
    .venv/bin/python train.py
    .venv/bin/python train.py --epochs 150 --imgsz 640 --name rubix_v2

Tip: with ~240 training images, 80-120 epochs is plenty and takes roughly
1-2 hours on this machine's CPU. Watch the "mAP50" line - if val mAP50 stops
improving for 25 epochs, training stops early automatically.
"""

import argparse
import sys
import time

from ultralytics import YOLO

from config import ROOT

DATASET = ROOT / "data.yaml"
if not DATASET.exists():
    DATASET = ROOT / "dataset" / "data.yaml"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--patience", type=int, default=25)
    ap.add_argument("--name", default="rubix")
    ap.add_argument("--base", default="yolov8n.pt", help="base checkpoint")
    args = ap.parse_args()

    if not DATASET.exists():
        raise SystemExit("dataset/data.yaml not found - run make_dataset.py first.")

    model = YOLO(args.base)          # downloads yolov8n.pt on first run
    t0 = time.time()
    model.train(
        data=str(DATASET),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        patience=args.patience,
        device="cpu",
        workers=2,                  # keep low on CPU
        project=str(ROOT / "runs"),
        name=args.name,
        exist_ok=True,
        plots=True,
        verbose=True,
    )
    mins = (time.time() - t0) / 60
    best = ROOT / "runs" / args.name / "weights" / "best.pt"
    print(f"\nFinished in {mins:.0f} min. Best weights: {best}")
    print(f"Now run:  {sys.executable} webcam.py")


if __name__ == "__main__":
    main()
