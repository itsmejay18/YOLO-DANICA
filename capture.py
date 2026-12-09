"""Capture training photos from the webcam into a class folder.

Usage:
    .venv/bin/python capture.py "Rubix 3x3"

Keys:
    SPACE  save a photo
    n      switch to the next class folder
    q      quit

Hold the object in front of the camera and press SPACE roughly every
1-2 seconds. Vary the angle, distance and background, but keep the
object fully inside the frame.
"""

import sys
import time
from pathlib import Path

import cv2

from config import ROOT, class_names

WINDOW = "capture"


def main() -> None:
    names = class_names()
    if not names:
        sys.exit("No class folders found next to this script.")

    if len(sys.argv) > 1:
        target = " ".join(sys.argv[1:])
        if target not in names:
            sys.exit(f"Unknown class '{target}'. Available: {names}")
        idx = names.index(target)
    else:
        idx = 0

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        sys.exit("Could not open the webcam (/dev/video0).")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    saved = {n: len(list((ROOT / n).glob("*.*"))) for n in names}
    last_save = 0.0

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        name = names[idx]
        count = saved[name]
        hud = f"[{idx + 1}/{len(names)}] {name}  saved: {count}"
        cv2.putText(frame, hud, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
        cv2.putText(frame, "SPACE=save   n=next class   q=quit",
                    (20, frame.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (255, 255, 255), 2)
        cv2.imshow(WINDOW, frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("n"):
            idx = (idx + 1) % len(names)
            continue
        if key == 32 and time.time() - last_save > 0.3:
            folder = ROOT / name
            folder.mkdir(exist_ok=True)
            shot = folder / f"{name.replace(' ', '_').lower()}_{count + 1:03d}.jpg"
            cv2.imwrite(str(shot), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
            saved[name] = count + 1
            last_save = time.time()
            print(f"saved {shot}")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
