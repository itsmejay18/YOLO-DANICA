"""Automatic annotation - one YOLO box per photo, no GUI.

This is the headless version of autolabel.py. It proposes a box with the same
GrabCut method, sanity-checks it, and writes the label straight to
labels_raw/<class>/<image>.txt (YOLO format: class cx cy w h, all 0-1).

Use this to bootstrap a dataset quickly, then review/adjust any bad boxes with
autolabel.py (drag a new box + ENTER).

Usage:
    .venv\\Scripts\\python.exe auto_annotate.py
    .venv\\Scripts\\python.exe auto_annotate.py --all          # redo everything
    .venv\\Scripts\\python.exe auto_annotate.py --class "rubix 2x2"
"""

import argparse
from pathlib import Path

import cv2

from autolabel import propose_box
from config import ROOT, class_dirs, images_in

LABELS_RAW = ROOT / "labels_raw"
MIN_AREA = 0.02   # ignore proposals smaller than 2% of the image
MAX_AREA = 0.90   # ignore proposals larger than 90% (usually background)


def fallback_box(w: int, h: int) -> tuple[int, int, int, int]:
    """Centered box covering 70% of the frame (safe default)."""
    bw, bh = int(w * 0.70), int(h * 0.70)
    return (w - bw) // 2, (h - bh) // 2, bw, bh


def clean_box(
    box: tuple[int, int, int, int] | None, w: int, h: int
) -> tuple[int, int, int, int]:
    """Clamp a proposal to the frame; fall back if it is clearly wrong."""
    if not box:
        return fallback_box(w, h)
    x, y, bw, bh = box
    x, y = max(0, x), max(0, y)
    bw, bh = min(bw, w - x), min(bh, h - y)
    if bw <= 4 or bh <= 4:
        return fallback_box(w, h)
    area = (bw * bh) / float(w * h)
    if area < MIN_AREA or area > MAX_AREA:
        return fallback_box(w, h)
    return x, y, bw, bh


def write_label(path: Path, cls_idx: int, img) -> None:
    h, w = img.shape[:2]
    x, y, bw, bh = clean_box(propose_box(img), w, h)
    cx, cy = (x + bw / 2) / w, (y + bh / 2) / h
    nw, nh = bw / w, bh / h
    out = LABELS_RAW / path.parent.name / (path.stem + ".txt")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(f"{cls_idx} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--class", dest="only", default=None,
                    help="only annotate this class folder")
    ap.add_argument("--all", action="store_true",
                    help="redo images that already have a label")
    args = ap.parse_args()

    dirs = class_dirs()
    names = [d.name for d in dirs]
    if args.only and args.only not in names:
        raise SystemExit(f"Unknown class '{args.only}'. Available: {names}")

    grand_total = 0
    for cls_idx, folder in enumerate(dirs):
        if args.only and folder.name != args.only:
            continue
        images = images_in(folder)
        done = skipped = unreadable = 0
        for img_path in images:
            label = LABELS_RAW / folder.name / (img_path.stem + ".txt")
            if label.exists() and not args.all:
                skipped += 1
                continue
            img = cv2.imread(str(img_path))
            if img is None:
                unreadable += 1
                continue
            write_label(img_path, cls_idx, img)
            done += 1
        grand_total += done
        print(f"{folder.name}: {done} annotated, {skipped} already labeled"
              + (f", {unreadable} unreadable" if unreadable else ""))

    print(f"\nDone. {grand_total} new label(s) in {LABELS_RAW}")
    print("Next: .venv\\Scripts\\python.exe make_dataset.py")


if __name__ == "__main__":
    main()
