# YOLO Rubik's Cube Detector

Detects your 3 trained objects live from the webcam:

| class | folder |
|---|---|
| Rubix 2x2 | `Rubix 2x2/` |
| Rubix 3x3 | `Rubix 3x3/` |
| Rubix pyraminx | `Rubix pyraminx/` |

Class name = folder name. Rename a folder to rename a class.

## Pipeline

```
raw photos (100 per folder)  →  autolabel.py  →  make_dataset.py  →  train.py  →  webcam.py
```

## 1. Put the photos in the folders

~100 photos per object, one object per photo. Good variety matters more than
count: rotate the cube, different angles, distances, lighting and backgrounds.
The cube should be fully inside the frame.

No camera shots yet? `python capture.py "Rubix 3x3"` saves webcam stills
(SPACE to shoot, `n` to switch class, `q` to quit).

## 2. Label (one box per photo)

```
.venv/bin/python autolabel.py                 # all unlabeled photos
.venv/bin/python autolabel.py "Rubix 2x2"     # just one class
.venv/bin/python autolabel.py --all           # redo everything
```

The tool proposes a box automatically. Press **ENTER** if it's right, **drag**
with the mouse to draw a correct one. `c` clear, `b` back, `q` quit.
Progress saves after every image — you can stop and resume any time.

## 3. Build the dataset (80/20 split)

```
.venv/bin/python make_dataset.py
```

## 4. Train

```
.venv/bin/python train.py
```

CPU training, yolov8n, ~1–2 hours for 100 epochs. It early-stops if the
validation score stalls. Weights land in `runs/rubix/weights/best.pt`.
Outputs to watch: `mAP50` should climb above ~0.8 for a clean dataset.

## 5. Live camera detection (the demo)

```
.venv/bin/python webcam.py
```

A window opens and draws boxes **only** for the 3 trained classes.
`s` saves a snapshot, `q` quits. Options: `--conf 0.6`, `--cam 1`, `--imgsz 640`.

Single image test: `.venv/bin/python predict.py some_photo.jpg`

## Notes

- Machine has no working GPU, so everything runs on CPU. Keep `--imgsz 480`
  in `webcam.py` for a smooth preview.
- The dataset folder layout is written by `make_dataset.py`; never edit it by
  hand — rerun the script instead.
- If detection is shaky: more varied photos beats more epochs. Re-label any
  photos where the box included lots of background.
- Environment: `.venv` (Python 3.12 + CPU torch + ultralytics), rebuilt with
  `uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python
  torch torchvision --index-url https://download.pytorch.org/whl/cpu &&
  uv pip install --python .venv/bin/python ultralytics`
