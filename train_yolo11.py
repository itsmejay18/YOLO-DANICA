"""Fine-tune YOLO11 Nano on the lab dataset (spec defaults).

Settings follow the lab sheet exactly:
    base yolo11n.pt, 50 epochs, patience 15, imgsz 640, batch 8, seed 42.

CPU-only machine, so this is slow; use the Colab notebook for GPU if available.
Usage:
    .venv/bin/python train_yolo11.py
    .venv/bin/python train_yolo11.py --epochs 5 --imgsz 320 --name dry_run
"""

import argparse
import json
import time

from ultralytics import YOLO

from config import ROOT

DATA = ROOT / "dataset_split" / "data.yaml"
RESULTS = ROOT / "results"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="yolo11n.pt")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--name", default="rubiks_yolo11")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--smoke", action="store_true",
                    help="1 epoch at 320 px to verify the wiring")
    args = ap.parse_args()

    if args.smoke:
        args.epochs, args.imgsz, args.name = 1, 320, f"{args.name}_smoke"

    if not DATA.exists():
        raise SystemExit("dataset_split/data.yaml missing - run split_dataset.py")

    cfg = dict(
        data=str(DATA),
        epochs=args.epochs,
        patience=args.patience,
        imgsz=args.imgsz,
        batch=args.batch,
        seed=args.seed,
        deterministic=True,
        device=args.device,
        workers=args.workers,
        project=str(ROOT / "runs"),
        name=args.name,
        exist_ok=True,
        plots=True,
        verbose=True,
    )

    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "train_config.json").write_text(json.dumps(
        {"base": args.base, **{k: v for k, v in cfg.items()
                               if k not in ("data", "project")},
         "data": str(DATA)}, indent=2))

    model = YOLO(args.base)
    t0 = time.time()
    model.train(**cfg)
    mins = (time.time() - t0) / 60

    run_dir = ROOT / "runs" / args.name
    best = run_dir / "weights" / "best.pt"
    print(f"\nFinished in {mins:.0f} min. Best weights: {best}")
    print(f"Next: .venv/bin/python evaluate_test.py --model {best.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
