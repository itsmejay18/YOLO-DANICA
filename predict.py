"""Run the trained model on an image or a folder of images.

Usage:
    .venv/bin/python predict.py photo.jpg
    .venv/bin/python predict.py "some/folder"
    .venv/bin/python predict.py photo.jpg --conf 0.6 --model runs/rubix/weights/best.pt

Annotated copies are written to predictions/.
"""

import argparse
from pathlib import Path

import cv2
from ultralytics import YOLO

from config import ROOT, CONF_THRESHOLD, IMG_EXTS
from webcam import find_model


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("source")
    ap.add_argument("--model", default=None)
    ap.add_argument("--conf", type=float, default=CONF_THRESHOLD)
    args = ap.parse_args()

    src = Path(args.source)
    if not src.is_absolute():
        src = ROOT / src
    if not src.exists():
        raise SystemExit(f"not found: {src}")

    model = YOLO(str(find_model(args.model)))
    out_dir = ROOT / "predictions"
    out_dir.mkdir(exist_ok=True)

    files = ([src] if src.is_file()
             else sorted(p for p in src.iterdir() if p.suffix.lower() in IMG_EXTS))

    for f in files:
        res = model.predict(str(f), conf=args.conf, imgsz=640, verbose=False)[0]
        out = out_dir / f"{f.stem}_pred{f.suffix}"
        cv2.imwrite(str(out), res.plot())
        found = [(model.names[int(b.cls[0])], float(b.conf[0])) for b in res.boxes]
        detail = ", ".join(f"{n} {c:.2f}" for n, c in found) or "nothing"
        print(f"{f.name}: {detail}  ->  {out}")


if __name__ == "__main__":
    main()
