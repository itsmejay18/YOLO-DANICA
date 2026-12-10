"""Semi-automatic labeling: one box per photo, confirm/adjust with the mouse.

Every photo is assumed to contain ONE object (the class folder it lives in).
A rough box is proposed automatically (GrabCut against the background); you
press ENTER if it looks right, or drag a new box with the mouse if it does not.

Usage:
    .venv/bin/python autolabel.py                # all classes, unlabeled only
    .venv/bin/python autolabel.py "Rubix 2x2"    # one class
    .venv/bin/python autolabel.py --all          # redo already-labeled images

Keys:
    ENTER / SPACE  accept box, save, next image
    mouse drag     draw a new box (replaces the current one)
    c              clear box
    b              back to previous image
    q              quit (progress is saved after every image)

Output: labels_raw/<class>/<image name>.txt in YOLO format (cx cy w h, 0-1).
"""

import sys
from pathlib import Path

import cv2
import numpy as np

from config import ROOT, class_names, class_dirs, images_in

LABELS_RAW = ROOT / "labels_raw"
WINDOW = "autolabel"
MAX_SIDE = 900          # display size cap
INFER_SIDE = 640        # size used for the auto proposal


# ---------------------------------------------------------------- proposal
def bg_box(small: np.ndarray) -> tuple[int, int, int, int] | None:
    """Bounding box from background-colour differencing (uniform table/desk).

    The object sits on a fairly even background, so the median border colour is
    a good background model. Everything that differs enough from it is
    foreground. This is much tighter than a GrabCut centre rect, which tends to
    swallow the table when the object is small in frame (e.g. the 2x2 cube).
    """
    sh, sw = small.shape[:2]
    b = max(3, int(0.04 * min(sh, sw)))
    border = np.vstack([
        small[:b].reshape(-1, 3), small[-b:].reshape(-1, 3),
        small[:, :b].reshape(-1, 3), small[:, -b:].reshape(-1, 3),
    ])
    bg_lab = cv2.cvtColor(border.reshape(-1, 1, 3), cv2.COLOR_BGR2LAB).reshape(-1, 3)
    median = np.median(bg_lab, axis=0)

    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
    dist = np.linalg.norm(lab - median, axis=2)
    mask = (dist > 80).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = [c for c in contours if cv2.contourArea(c) > 0.01 * mask.size]
    if not contours:
        return None

    # Union the significant blobs so a cube split into faces still gets one box.
    areas = [cv2.contourArea(c) for c in contours]
    keep = [c for c, a in zip(contours, areas) if a >= 0.25 * max(areas)]
    rects = [cv2.boundingRect(c) for c in keep]
    x = min(r[0] for r in rects)
    y = min(r[1] for r in rects)
    x2 = max(r[0] + r[2] for r in rects)
    y2 = max(r[1] + r[3] for r in rects)

    if (x2 - x) * (y2 - y) < 0.03 * sh * sw:      # implausibly small
        return None
    # A few percent of margin so the box never clips the object.
    pad = int(0.03 * max(x2 - x, y2 - y))
    return (max(0, x - pad), max(0, y - pad),
            min(sw, x2 + pad), min(sh, y2 + pad))


def grabcut_box(small: np.ndarray) -> tuple[int, int, int, int] | None:
    """Fallback: GrabCut seeded by a centre rect (works on cluttered scenes)."""
    sh, sw = small.shape[:2]

    rect = (int(sw * 0.08), int(sh * 0.08), int(sw * 0.84), int(sh * 0.84))
    mask = np.zeros((sh, sw), np.uint8)
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(small, mask, rect, bgd, fgd, 3, cv2.GC_INIT_WITH_RECT)
    except cv2.error:
        return None

    fg = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    c = max(contours, key=cv2.contourArea)
    if cv2.contourArea(c) < 0.02 * sh * sw:      # proposal is useless, fall back
        return None
    x, y, bw, bh = cv2.boundingRect(c)
    return (x, y, bw, bh)        # coords in `small`, scaled by propose_box


def propose_box(img: np.ndarray) -> tuple[int, int, int, int] | None:
    """Tight box around the object, in full-resolution coordinates.

    Tries background differencing first (tight, fast, ideal for these photos
    against a table/desk) and falls back to GrabCut when that finds nothing.
    """
    h, w = img.shape[:2]
    s = min(1.0, INFER_SIDE / max(h, w))
    small = cv2.resize(img, (int(w * s), int(h * s))) if s < 1 else img.copy()

    box = bg_box(small) or grabcut_box(small)
    if box is None:
        return None

    x, y, bw, bh = box
    inv = 1.0 / s
    return (int(x * inv), int(y * inv), int(bw * inv), int(bh * inv))


# ---------------------------------------------------------------- labeling
class App:
    def __init__(self, items: list[tuple[Path, int]], names: list[str]):
        self.items = items
        self.names = names
        self.i = 0
        self.box: tuple[int, int, int, int] | None = None
        self.drag_start: tuple[int, int] | None = None
        self.img = None
        self.scale = 1.0

        cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(WINDOW, self.on_mouse)

    # -- helpers
    def load(self) -> bool:
        while self.i < len(self.items):
            path, cls_idx = self.items[self.i]
            img = cv2.imread(str(path))
            if img is None:
                print(f"skip unreadable: {path}")
                self.i += 1
                continue
            self.img = img
            self.cls_idx = cls_idx
            self.path = path
            h, w = img.shape[:2]
            self.scale = min(1.0, MAX_SIDE / max(h, w))
            self.box = propose_box(img)
            return True
        return False

    def draw(self) -> np.ndarray:
        disp = cv2.resize(self.img, None, fx=self.scale, fy=self.scale)
        if self.box:
            x, y, w, h = [int(v * self.scale) for v in self.box]
            cv2.rectangle(disp, (x, y), (x + w, y + h), (0, 255, 0), 2)
        name = self.names[self.cls_idx]
        hud = f"{self.i + 1}/{len(self.items)}  [{self.cls_idx}] {name}  {self.path.name}"
        cv2.putText(disp, hud, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(disp, "ENTER=accept  drag=redraw  c=clear  b=back  q=quit",
                    (10, disp.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (255, 255, 255), 2)
        return disp

    def save(self) -> None:
        x, y, w, h = self.box
        ih, iw = self.img.shape[:2]
        cx, cy = (x + w / 2) / iw, (y + h / 2) / ih
        nw, nh = w / iw, h / ih
        out = LABELS_RAW / self.path.parent.name / (self.path.stem + ".txt")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(f"{self.cls_idx} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}\n")

    # -- mouse
    def on_mouse(self, event, mx, my, flags, _):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.drag_start = (mx, my)
        elif event == cv2.EVENT_MOUSEMOVE and self.drag_start and flags & cv2.EVENT_FLAG_LBUTTON:
            x0, y0 = self.drag_start
            x1, y1 = max(x0, mx), max(y0, my)
            disp = cv2.resize(self.img, None, fx=self.scale, fy=self.scale)
            cv2.rectangle(disp, (x0, y0), (x1, y1), (0, 255, 0), 2)
            cv2.imshow(WINDOW, disp)
        elif event == cv2.EVENT_LBUTTONUP and self.drag_start:
            x0, y0 = self.drag_start
            x1, y1 = max(x0, mx), max(y0, my)
            self.drag_start = None
            inv = 1 / self.scale
            x0, y0, x1, y1 = [int(v * inv) for v in (x0, y0, x1, y1)]
            ih, iw = self.img.shape[:2]
            x0, y0 = max(0, x0), max(0, y0)
            x1, y1 = min(iw, x1), min(ih, y1)
            if x1 - x0 > 4 and y1 - y0 > 4:
                self.box = (x0, y0, x1 - x0, y1 - y0)

    # -- main loop
    def run(self) -> None:
        if not self.load():
            print("Nothing to label.")
            return
        while True:
            cv2.imshow(WINDOW, self.draw())
            key = cv2.waitKey(20) & 0xFF

            if key == ord("q"):
                break
            elif key in (13, 32):                 # ENTER / SPACE
                if self.box:
                    self.save()
                    self.i += 1
                if not self.load():
                    print("Done.")
                    break
            elif key == ord("c"):
                self.box = None
            elif key == ord("b"):
                self.i = max(0, self.i - 1)
                self.load()

        cv2.destroyAllWindows()


def collect(names: list[str], only: str | None, redo: bool) -> list[tuple[Path, int]]:
    items = []
    dirs = class_dirs()
    for cls_idx, folder in enumerate(dirs):
        if only and folder.name != only:
            continue
        for img in images_in(folder):
            lbl = LABELS_RAW / folder.name / (img.stem + ".txt")
            if lbl.exists() and not redo:
                continue
            items.append((img, cls_idx))
    return items


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    redo = "--all" in sys.argv
    names = class_names()
    if not names:
        sys.exit("No class folders found.")

    only = args[0] if args else None
    if only and only not in names:
        sys.exit(f"Unknown class '{only}'. Available: {names}")

    items = collect(names, only, redo)
    total = sum(len(images_in(d)) for d in class_dirs() if not only or d.name == only)
    print(f"{len(items)} of {total} images still need a box (classes: "
          f"{[n for n in names if not only or n == only]})")
    if not items:
        return
    App(items, names).run()


if __name__ == "__main__":
    main()
