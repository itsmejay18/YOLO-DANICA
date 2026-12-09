"""Build the YOLO dataset from the class folders + labels_raw.

Copies every labeled image into dataset/images/{train,val} and its label into
dataset/labels/{train,val}, then writes dataset/data.yaml.

Usage:
    .venv/bin/python make_dataset.py [--val 0.2] [--seed 42]
"""

import argparse
import random
import shutil

from config import ROOT, VAL_FRACTION, class_dirs, images_in

LABELS_RAW = ROOT / "labels_raw"
DATASET = ROOT / "dataset"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--val", type=float, default=VAL_FRACTION)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    names = []

    if DATASET.exists():
        shutil.rmtree(DATASET)
    for split in ("train", "val"):
        (DATASET / "images" / split).mkdir(parents=True)
        (DATASET / "labels" / split).mkdir(parents=True)

    for cls_idx, folder in enumerate(class_dirs()):
        names.append(folder.name)
        imgs = [
            p for p in images_in(folder)
            if (LABELS_RAW / folder.name / (p.stem + ".txt")).exists()
        ]
        rng.shuffle(imgs)
        n_val = max(1, round(len(imgs) * args.val)) if imgs else 0
        val, train = imgs[:n_val], imgs[n_val:]

        for split, group in (("train", train), ("val", val)):
            for img in group:
                stem = f"{cls_idx}_{img.stem}"
                shutil.copy2(img, DATASET / "images" / split / f"{stem}{img.suffix.lower()}")
                shutil.copy2(
                    LABELS_RAW / folder.name / (img.stem + ".txt"),
                    DATASET / "labels" / split / f"{stem}.txt",
                )
        missing = len(images_in(folder)) - len(imgs)
        print(f"{folder.name}: {len(train)} train / {len(val)} val"
              + (f"  ({missing} unlabeled, skipped)" if missing else ""))

    lines = [
        f"path: {DATASET.as_posix()}",
        "train: images/train",
        "val: images/val",
        f"nc: {len(names)}",
        "names:",
    ]
    lines += [f'  {i}: "{n}"' for i, n in enumerate(names)]

    # Two copies: one next to the images, one at the repo root (easy to find).
    yaml = DATASET / "data.yaml"
    yaml.write_text("\n".join(lines) + "\n")
    root_yaml = ROOT / "data.yaml"
    root_yaml.write_text("\n".join(lines) + "\n")
    print(f"\nwrote {yaml}")
    print(f"wrote {root_yaml}")
    total = sum(1 for _ in (DATASET / "images").rglob("*.*"))
    print(f"{total} images in the dataset")
    if total == 0:
        print("Nothing copied - run autolabel.py first.")


if __name__ == "__main__":
    main()
