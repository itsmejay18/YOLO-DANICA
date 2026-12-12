"""Central config.

The three class folders sitting next to this file are the classes.
Folder name == class name, so to rename a class just rename its folder.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parent

# Folders that are NOT class folders.
EXCLUDE = {".venv", "dataset", "labels_raw", "runs", "scripts", ".git",
           "weights", "__pycache__", "snapshots", "predictions",
           "custom_dataset", "dataset_split", "results"}
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Labeling / dataset settings
VAL_FRACTION = 0.2          # 20% of each class used for validation
CONF_THRESHOLD = 0.25       # default confidence for live detection (lab spec)


def is_image(p: Path) -> bool:
    return p.suffix.lower() in IMG_EXTS


def open_camera(index: int = 0, backend: str = "auto"):
    """Open a local camera, falling back across Windows backends.

    Returns an opened cv2.VideoCapture that has already delivered a frame,
    or None. backend: "auto", "msmf" or "dshow".
    """
    import cv2

    flags = {"msmf": cv2.CAP_MSMF, "dshow": cv2.CAP_DSHOW}
    # DirectShow first: OpenCV's MSMF backend is unreliable on some webcams.
    order = [flags[backend]] if backend in flags else [
        cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY,
    ]
    for flag in order:
        cap = cv2.VideoCapture(index, flag)
        if cap.isOpened():
            try:
                ok, _ = cap.read()      # warm up and confirm it really works
            except cv2.error:
                ok = False
            if ok:
                return cap
        cap.release()
    return None


def class_dirs() -> list[Path]:
    """All class folders, in a stable order."""
    return sorted(
        p for p in ROOT.iterdir()
        if p.is_dir() and p.name not in EXCLUDE
        and not p.name.startswith((".", "_"))
    )


def class_names() -> list[str]:
    return [p.name for p in class_dirs()]


def images_in(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.is_file() and is_image(p))


if __name__ == "__main__":
    for i, name in enumerate(class_names()):
        print(f"{i}: {name}  ({len(images_in(class_dirs()[i]))} images)")
