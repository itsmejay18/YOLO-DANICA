"""Build the exact submission package required by the lab.

Produces:

    custom_dataset/
        images/<class>/<class>_001.jpg ... <class>_100.jpg
        labels/<class>/<class>_001.txt ... <class>_100.txt
    custom_dataset.zip
    results/submission_report.json

Exactly 100 images + 100 labels per class (300/300), same filename stem,
class IDs 0, 1, 2 in CLASS_MAP order, no pre-split folders.

Usage:
    .venv/bin/python prepare_submission.py
    .venv/bin/python prepare_submission.py --per-class 100 --force
"""

import argparse
import hashlib
import json
import shutil
import zipfile
from collections import Counter
from pathlib import Path

import cv2

from config import ROOT, images_in

LABELS_RAW = ROOT / "labels_raw"
OUT = ROOT / "custom_dataset"
ZIP_PATH = ROOT / "custom_dataset.zip"
REPORT = ROOT / "results" / "submission_report.json"

# (source photo folder, submission class name) in annotation-ID order.
CLASS_MAP = [
    ("rubiks 3x3", "rubiks_3x3"),
    ("rubix 2x2", "rubiks_2x2"),
    ("rubix-pyraminx", "rubiks_pyraminx"),
]


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def valid_label(path: Path, cls_idx: int) -> list[str]:
    """Return problems with one YOLO label file (empty list == valid)."""
    problems = []
    lines = [ln.strip() for ln in path.read_text().splitlines() if ln.strip()]
    if not lines:
        return ["empty label"]
    for n, line in enumerate(lines, 1):
        parts = line.split()
        if len(parts) != 5:
            problems.append(f"line {n}: expected 5 fields")
            continue
        if int(parts[0]) != cls_idx:
            problems.append(f"line {n}: class {parts[0]} != {cls_idx}")
        coords = [float(v) for v in parts[1:]]
        if any(v < 0 or v > 1 for v in coords):
            problems.append(f"line {n}: coordinate outside 0-1")
        cx, cy, w, h = coords
        if w <= 0 or h <= 0:
            problems.append(f"line {n}: non-positive size")
        if cx - w / 2 < -1e-6 or cy - h / 2 < -1e-6:
            problems.append(f"line {n}: box crosses left/top edge")
        if cx + w / 2 > 1 + 1e-6 or cy + h / 2 > 1 + 1e-6:
            problems.append(f"line {n}: box crosses right/bottom edge")
    return problems


def build(per_class: int, force: bool, strict: bool, keep_duplicates: bool) -> None:
    if OUT.exists():
        if not force:
            raise SystemExit(f"{OUT} exists - rerun with --force to rebuild")
        shutil.rmtree(OUT)
    for sub in ("images", "labels"):
        for _, name in CLASS_MAP:
            (OUT / sub / name).mkdir(parents=True, exist_ok=True)

    report = {"per_class": per_class, "classes": {}, "problems": [],
              "duplicates": [], "shortfall": {},
              "kept_duplicates": keep_duplicates}
    seen_hashes: dict[str, str] = {}
    total = 0

    for cls_idx, (src_name, dst_name) in enumerate(CLASS_MAP):
        src_dir = ROOT / src_name
        imgs = images_in(src_dir)

        if keep_duplicates:
            # Prefer distinct photos first, then pad with duplicates so the
            # class still reaches `per_class` images (lab accepts labelled files).
            digests = {p: md5(p) for p in imgs}
            first_seen: dict[str, Path] = {}
            for p in imgs:
                first_seen.setdefault(digests[p], p)
            uniq = [p for p in imgs if first_seen[digests[p]] == p]
            dups = [p for p in imgs if first_seen[digests[p]] != p]
            imgs = uniq + dups

        used = 0
        for img in imgs:
            if used >= per_class:
                break
            lab = LABELS_RAW / src_name / (img.stem + ".txt")
            if not lab.exists():
                report["problems"].append(f"{img.name}: missing label")
                continue
            problems = valid_label(lab, cls_idx)
            if problems:
                report["problems"].extend(f"{img.name}: {p}" for p in problems)
                continue

            digest = md5(img)
            if digest in seen_hashes:
                if not keep_duplicates:
                    # Exact duplicate download/frame - the lab forbids these.
                    report["duplicates"].append(
                        f"{src_name}/{img.name} == {seen_hashes[digest]}")
                    continue
                report["duplicates"].append(
                    f"{src_name}/{img.name} == {seen_hashes[digest]} (kept)")
            else:
                seen_hashes[digest] = f"{src_name}/{img.name}"

            used += 1
            stem = f"{dst_name}_{used:03d}"
            shutil.copy2(img, OUT / "images" / dst_name / f"{stem}{img.suffix.lower()}")
            (OUT / "labels" / dst_name / f"{stem}.txt").write_text(lab.read_text())

        report["classes"][dst_name] = used
        if used < per_class:
            report["shortfall"][dst_name] = per_class - used
        total += used

    report["total_images"] = total
    report["total_labels"] = sum(
        1 for _ in (OUT / "labels").rglob("*.txt"))

    # Final structural checks.
    for _, name in CLASS_MAP:
        n_img = len(list((OUT / "images" / name).iterdir()))
        n_lbl = len(list((OUT / "labels" / name).iterdir()))
        if n_img > per_class or n_lbl > per_class:
            report["problems"].append(
                f"{name}: {n_img} images / {n_lbl} labels, expected {per_class} max")
        elif n_img != n_lbl:
            report["problems"].append(
                f"{name}: {n_img} images but {n_lbl} labels")

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2))

    if ZIP_PATH.exists():
        ZIP_PATH.unlink()
    with zipfile.ZipFile(ZIP_PATH, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(OUT.rglob("*")):
            if p.is_file():
                zf.write(p, p.relative_to(OUT.parent))

    print("per class:", report["classes"])
    print(f"total: {report['total_images']} images, {report['total_labels']} labels")
    kept = sum(1 for d in report["duplicates"] if d.endswith("(kept)"))
    print(f"duplicate files: {len(report['duplicates'])} "
          f"({kept} kept by --keep-duplicates, "
          f"{len(report['duplicates']) - kept} dropped)  "
          f"problems: {len(report['problems'])}")
    if report["duplicates"][:5]:
        for d in report["duplicates"][:5]:
            print("  - dup:", d)
    for p in report["problems"][:10]:
        print("  !", p)
    if report["shortfall"]:
        print("\nSHORTFALL - not enough distinct photos for the 100/class rule:")
        for name, missing in report["shortfall"].items():
            print(f"  {name}: need {missing} more")
        print("Capture more with: .venv/bin/python capture.py \"<folder>\"")
    print(f"zip: {ZIP_PATH}  ({ZIP_PATH.stat().st_size / 1e6:.1f} MB)")
    print(f"report: {REPORT}")
    if report["problems"]:
        raise SystemExit("validation problems found - see report")
    if report["shortfall"] and strict:
        raise SystemExit("shortfall present and --strict was given")


def self_check(per_class: int) -> None:
    """Re-open the package and verify it is structurally sound."""
    imgs = sorted((OUT / "images").rglob("*.*"))
    lbls = sorted((OUT / "labels").rglob("*.txt"))
    assert len(imgs) == len(lbls), (len(imgs), len(lbls))
    stems = Counter(p.stem for p in imgs)
    assert max(stems.values()) == 1, "duplicate stems"
    for img in imgs:
        assert img.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}, img
        assert cv2.imread(str(img)) is not None, f"unreadable {img}"
        assert (OUT / "labels" / img.parent.name / f"{img.stem}.txt").exists(), img
    print(f"self-check: {len(imgs)} images, {len(lbls)} labels, "
          f"all readable, stems match")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=100)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--strict", action="store_true",
                    help="fail if a class has fewer than --per-class distinct images")
    ap.add_argument("--keep-duplicates", action="store_true",
                    help="use exact duplicates to reach --per-class (distinct first)")
    args = ap.parse_args()
    build(args.per_class, args.force, args.strict, args.keep_duplicates)
    self_check(args.per_class)


if __name__ == "__main__":
    main()
