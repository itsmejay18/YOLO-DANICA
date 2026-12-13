"""Deterministic 70/20/10 train/val/test split of custom_dataset/.

Reads the flat package (custom_dataset/images|<labels>/<class>) and writes the
Ultralytics layout used for training:

    dataset_split/images/{train,val,test}/<class>_NNN.jpg
    dataset_split/labels/{train,val,test}/<class>_NNN.txt
    dataset_split/data.yaml      (train / val / test + names)
    results/split.json           (exact file lists, for the report)

Split is per class, seeded, so every split contains all three classes and no
image appears twice. Usage:
    .venv/bin/python split_dataset.py
    .venv/bin/python split_dataset.py --seed 42 --train 0.7 --val 0.2
"""

import argparse
import json
import random
import shutil
from pathlib import Path

from config import ROOT

SRC = ROOT / "custom_dataset"
OUT = ROOT / "dataset_split"
RESULTS = ROOT / "results"

# Class-ID order must match prepare_submission.CLASS_MAP and the IDs inside
# the label files: 0 = 3x3, 1 = 2x2, 2 = pyraminx.
CLASSES = ["rubiks_3x3", "rubiks_2x2", "rubiks_pyraminx"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--train", type=float, default=0.70)
    ap.add_argument("--val", type=float, default=0.20)
    args = ap.parse_args()

    if not (SRC / "images").exists():
        raise SystemExit("custom_dataset/ missing - run prepare_submission.py first")

    if OUT.exists():
        shutil.rmtree(OUT)
    for split in ("train", "val", "test"):
        (OUT / "images" / split).mkdir(parents=True)
        (OUT / "labels" / split).mkdir(parents=True)

    rng = random.Random(args.seed)
    found = sorted(p.name for p in (SRC / "images").iterdir() if p.is_dir())
    if set(found) != set(CLASSES):
        raise SystemExit(f"class folders {found} != expected {CLASSES}")
    for cls_id, cls in enumerate(CLASSES):
        for label in (SRC / "labels" / cls).glob("*.txt"):
            parts = label.read_text().split()
            if parts and int(float(parts[0])) != cls_id:
                raise SystemExit(
                    f"{label}: class {parts[0]} != {cls_id}; "
                    "fix the labels before writing data.yaml")
    classes = CLASSES
    split_names = {}
    for cls in classes:
        imgs = sorted((SRC / "images" / cls).iterdir())
        rng.shuffle(imgs)
        n = len(imgs)
        n_train = int(round(n * args.train))
        n_val = int(round(n * args.val))
        parts = {
            "train": imgs[:n_train],
            "val": imgs[n_train:n_train + n_val],
            "test": imgs[n_train + n_val:],
        }
        for split, group in parts.items():
            for img in group:
                label = SRC / "labels" / cls / f"{img.stem}.txt"
                if not label.exists():
                    raise SystemExit(f"missing label for {img}")
                shutil.copy2(img, OUT / "images" / split / img.name)
                shutil.copy2(label, OUT / "labels" / split / f"{img.stem}.txt")
        split_names[cls] = {k: [p.name for p in v] for k, v in parts.items()}
        print(f"{cls:16s} train={len(parts['train']):3d} "
              f"val={len(parts['val']):3d} test={len(parts['test']):3d}")

    lines = [
        f"path: {OUT.as_posix()}",
        "train: images/train",
        "val: images/val",
        "test: images/test",
        f"nc: {len(classes)}",
        "names:",
    ]
    lines += [f'  {i}: "{n}"' for i, n in enumerate(classes)]
    (OUT / "data.yaml").write_text("\n".join(lines) + "\n")

    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "split.json").write_text(json.dumps(
        {"seed": args.seed, "train": args.train, "val": args.val,
         "classes": classes, "files": split_names}, indent=2))

    counts = {s: len(list((OUT / "images" / s).iterdir()))
              for s in ("train", "val", "test")}
    print(f"\n{counts}  ->  {OUT / 'data.yaml'}")
    print(f"manifest: {RESULTS / 'split.json'}")


if __name__ == "__main__":
    main()
