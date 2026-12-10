"""Package training/evaluation artifacts into object_detection_results.zip.

Includes the run folder (curves, confusion matrix, results.csv, weights),
results/ (test metrics, split manifest, submission report), data.yaml and the
written report if present.

Usage:
    .venv/bin/python export_results.py
    .venv/bin/python export_results.py --run runs/rubiks_yolo11
"""

import argparse
import zipfile
from pathlib import Path

from config import ROOT

ZIP_PATH = ROOT / "object_detection_results.zip"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=None)
    ap.add_argument("--out", default=str(ZIP_PATH))
    args = ap.parse_args()

    if args.run:
        run = Path(args.run)
        if not run.is_absolute():
            run = ROOT / run
    else:
        cands = sorted((ROOT / "runs").glob("*/weights/best.pt"),
                       key=lambda p: p.stat().st_mtime, reverse=True)
        if not cands:
            raise SystemExit("no trained run found in runs/")
        run = cands[0].parent.parent

    if not run.exists():
        raise SystemExit(f"run not found: {run}")

    extras = [
        ROOT / "results",
        ROOT / "dataset_split" / "data.yaml",
        ROOT / "REPORT.md",
        ROOT / "custom_dataset.zip",
    ]

    out = Path(args.out)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(run.rglob("*")):
            if p.is_file():
                zf.write(p, Path("runs") / run.name / p.relative_to(run))
        for extra in extras:
            if extra.is_file():
                zf.write(extra, extra.name)
            elif extra.is_dir():
                for p in sorted(extra.rglob("*")):
                    if p.is_file():
                        zf.write(p, extra.name / p.relative_to(extra))

    with zipfile.ZipFile(out) as zf:
        names = zf.namelist()
    print(f"{out}  ({out.stat().st_size / 1e6:.1f} MB, {len(names)} files)")
    for n in names[:15]:
        print("  ", n)
    if len(names) > 15:
        print(f"   ... and {len(names) - 15} more")


if __name__ == "__main__":
    main()
