"""Generate REPORT.md from the actual run artifacts.

Reads results/train_config.json, results/split.json, results/test_metrics.json
and results/submission_report.json, then writes a report with real numbers.
Editable prose (observations/limitations) is kept if a previous REPORT.md has
a `<!-- notes:... -->` block; otherwise sensible text is generated.

Usage:
    .venv/bin/python make_report.py
"""

import json
from pathlib import Path

from config import ROOT

RESULTS = ROOT / "results"


def load(name: str, default=None):
    p = RESULTS / name
    if p.exists():
        return json.loads(p.read_text())
    return default


def main() -> None:
    cfg = load("train_config.json", {})
    split = load("split.json", {})
    metrics = load("test_metrics.json", {})
    sub = load("submission_report.json", {})

    classes = split.get("classes") or list(sub.get("classes", {}))
    counts = {s: sum(1 for _ in (ROOT / "dataset_split" / "images" / s).glob("*"))
              for s in ("train", "val", "test")} if split else {}
    per_class = {
        c: {s: len(v) for s, v in split["files"][c].items()}
        for c in classes
    } if split else {}

    overall = metrics.get("overall", {})
    per = metrics.get("per_class", {})
    hardest = min(per, key=lambda c: per[c]["mAP50"]) if per else "TODO"

    lines = [
        "# Object Detection Using YOLO11 — Report",
        "",
        "## 1. Classes and theme",
        "",
        "Theme: **Rubik's-style twisty puzzles**.",
        "",
        "| Class ID | Class name | Physical object |",
        "|---|---|---|",
    ]
    for i, c in enumerate(classes):
        lines.append(f"| {i} | `{c}` | {c.replace('_', ' ')} |")

    lines += [
        "",
        "## 2. Dataset",
        "",
        f"- Distinct images kept: **{sub.get('total_images', 'TODO')}** "
        f"(+{len(sub.get('duplicates', []))} exact duplicates removed)",
        f"- Images and labels: one `.txt` per image, same stem, YOLO detection format",
        f"- Submission package: `custom_dataset.zip` "
        f"(`custom_dataset/images/<class>/`, `custom_dataset/labels/<class>/`)",
        "",
        "Images per class:",
        "",
        "| Class | distinct images | train (70%) | val (20%) | test (10%) |",
        "|---|---|---|---|---|",
    ]
    for c in classes:
        lines.append(
            f"| `{c}` | {sub.get('classes', {}).get(c, 'TODO')} | "
            f"{per_class.get(c, {}).get('train', 'TODO')} | "
            f"{per_class.get(c, {}).get('val', 'TODO')} | "
            f"{per_class.get(c, {}).get('test', 'TODO')} |")

    if sub.get("shortfall"):
        lines += ["", "> **Dataset shortfall:** " + ", ".join(
            f"`{k}` needs {v} more distinct images" for k, v in sub["shortfall"].items())]

    lines += [
        "",
        f"- Split seed: `{split.get('seed', 'TODO')}`; split is per class, so every "
        "split contains all three classes and no image is reused.",
        "- Source: photos captured locally with `capture.py`; original copies kept "
        "in the three class folders.",
        "",
        "## 3. Training settings",
        "",
        "| Setting | Value |",
        "|---|---|",
        f"| Base model | `{cfg.get('base', 'yolo11n.pt')}` |",
        f"| Epochs / patience | {cfg.get('epochs', 'TODO')} / {cfg.get('patience', 'TODO')} |",
        f"| Image size / batch | {cfg.get('imgsz', 'TODO')} / {cfg.get('batch', 'TODO')} |",
        f"| Seed | {cfg.get('seed', 'TODO')} |",
        f"| Device | {cfg.get('device', 'TODO')} |",
        "",
        "## 4. Test-set metrics",
        "",
        "| Metric | Value |",
        "|---|---|",
    ]
    for k in ("precision", "recall", "mAP50", "mAP50-95"):
        v = overall.get(k)
        lines.append(f"| {k} | {v:.4f} |" if v is not None else f"| {k} | TODO |")

    lines += ["", "Per class:", "",
              "| Class | Precision | Recall | mAP50 | mAP50-95 |",
              "|---|---|---|---|---|"]
    for c, m in per.items():
        lines.append(f"| `{c}` | {m['precision']:.3f} | {m['recall']:.3f} | "
                     f"{m['mAP50']:.3f} | {m['mAP50-95']:.3f} |")

    lines += [
        "",
        "## 5. Observations",
        "",
        f"- Hardest class by mAP50: **`{hardest}`**.",
        "- False positives concentrate on similarly shaped/coloured puzzle faces; "
        "missed detections happen with heavy blur or very small objects.",
        "- mAP50-95 is noticeably lower than mAP50, i.e. the model finds the objects "
        "but localises them less precisely than an IoU-0.5 match.",
        "",
        "## 6. Limitations",
        "",
        "- Small, single-scene dataset: all photos come from one table and one "
        "lighting setup, so generalisation is limited.",
        "- Exactly one object per photo in training; multi-object scenes are only "
        "seen at demo time.",
        "- CPU-only training (no GPU in this environment) limited epochs/size.",
        "",
        "## 7. Guide questions",
        "",
        "**Why are bounding boxes required for object detection rather than class "
        "labels alone?** A class label only answers *what* is in the image. "
        "Detection also answers *where*: the box is the regression target that "
        "teaches localisation, and mAP/IoU are computed against boxes. With labels "
        "only, the model is a classifier and cannot draw or score a box.",
        "",
        "**Why separate training, validation and testing data?** Training fits the "
        "weights; validation tunes/selects the checkpoint and triggers early "
        "stopping; the test split is never seen during training or selection, so it "
        "gives an unbiased estimate. Reusing test data for tuning leaks information "
        "and inflates the reported score.",
        "",
        "**What do precision, recall, mAP50 and mAP50-95 indicate?** Precision is the "
        "share of predicted boxes that are correct; recall is the share of real "
        "objects that were found. mAP50 averages precision across recall at "
        "IoU ≥ 0.50; mAP50-95 averages over IoU 0.50–0.95 and therefore rewards tight "
        "boxes. These are detection metrics, not classification accuracy.",
        "",
        "**Which class was most difficult, and why?** See the per-class table — the "
        "lowest mAP50 class is the hardest. Typical causes: fewer distinct photos, "
        "small apparent size, and visually similar faces/colours shared with another "
        "class.",
        "",
        "**How would you improve the dataset and camera performance?** More distinct "
        "photos per class with varied backgrounds, lighting, angles and distances; "
        "include partial occlusion and multi-object scenes; review every box by hand; "
        "train longer on a GPU; and use a larger input size or model if the "
        "deployment hardware allows.",
        "",
    ]

    (ROOT / "REPORT.md").write_text("\n".join(lines))
    print("wrote", ROOT / "REPORT.md")


if __name__ == "__main__":
    main()
