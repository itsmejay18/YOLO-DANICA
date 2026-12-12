"""Live webcam detection with the trained model.

A window pops up and draws a box + label ONLY for the objects the model was
trained on (your 3 cube classes). Nothing else is reported.

Usage:
    .venv/bin/python webcam.py
    .venv/bin/python webcam.py --conf 0.6 --model runs/rubix/weights/best.pt

Keys:
    q  quit        s  save a snapshot to snapshots/
"""

import argparse
import time
from pathlib import Path

import cv2
from ultralytics import YOLO

from config import CONF_THRESHOLD, ROOT, open_camera

WINDOW = "YOLO - trained objects"
COLORS = [(0, 220, 0), (0, 165, 255), (255, 80, 80),
          (180, 105, 255), (0, 255, 255), (255, 255, 0)]


def find_model(explicit: str | None) -> Path:
    if explicit:
        p = Path(explicit)
        if not p.is_absolute():
            p = ROOT / p
        if not p.exists():
            raise SystemExit(f"model not found: {p}")
        return p
    cands = sorted((ROOT / "runs").glob("**/weights/best.pt"),
                   key=lambda p: p.stat().st_mtime, reverse=True)
    if not cands:
        raise SystemExit("No trained model found in runs/. Run train.py first.")
    print(f"using newest model: {cands[0]}")
    return cands[0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    ap.add_argument("--conf", type=float, default=CONF_THRESHOLD)
    ap.add_argument("--cam", type=int, default=0)
    ap.add_argument("--imgsz", type=int, default=480)   # smaller = faster on CPU
    ap.add_argument("--backend", choices=("auto", "msmf", "dshow"),
                    default="auto", help="camera backend (default: auto)")
    args = ap.parse_args()

    model = YOLO(str(find_model(args.model)))
    names = model.names
    print("trained classes:", [names[i] for i in sorted(names)])

    cap = open_camera(args.cam, args.backend)
    if cap is None:
        raise SystemExit(
            f"Could not open camera {args.cam}. Try --cam 1, or --backend dshow."
        )

    (ROOT / "snapshots").mkdir(exist_ok=True)
    prev, fps = time.time(), 0.0

    misses = 0
    while True:
        try:
            ok, frame = cap.read()
        except cv2.error:
            ok, frame = False, None
        if not ok:
            misses += 1
            if misses > 50:            # ~2 s of dropped frames -> give up
                print("Camera stopped delivering frames.")
                break
            time.sleep(0.04)
            continue
        misses = 0
        t0 = time.time()
        res = model.predict(frame, imgsz=args.imgsz, conf=args.conf, verbose=False)[0]

        for box in res.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            cls = int(box.cls[0])
            conf = float(box.conf[0])
            color = COLORS[cls % len(COLORS)]
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            label = f"{names[cls]} {conf:.2f}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
            cv2.rectangle(frame, (x1, y1 - th - 10), (x1 + tw + 8, y1), color, -1)
            cv2.putText(frame, label, (x1 + 4, y1 - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)

        fps = 0.9 * fps + 0.1 * (1.0 / max(time.time() - t0, 1e-6))
        info = f"{fps:4.1f} FPS   {len(res.boxes)} object(s)   conf>={args.conf:.2f}"
        cv2.putText(frame, info, (12, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.75, (0, 255, 0), 2)
        cv2.putText(frame, "q=quit  s=snapshot", (12, frame.shape[0] - 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.imshow(WINDOW, frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("s"):
            out = ROOT / "snapshots" / f"snap_{int(time.time())}.jpg"
            cv2.imwrite(str(out), frame)
            print("saved", out)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
