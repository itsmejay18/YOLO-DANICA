# YOLO Rubik's Cube Detector

Detects **3 trained objects** live from your local webcam:

| class | folder |
|---|---|
| `rubiks 3x3` | `rubiks 3x3/` |
| `rubix 2x2` | `rubix 2x2/` |
| `rubix-pyraminx` | `rubix-pyraminx/` |.......

The folder name is the class name. The class order is alphabetical, so the
model's class IDs are `0 = rubiks 3x3`, `1 = rubix 2x2`, `2 = rubix-pyraminx`.

## Pipeline

```
raw photos  ->  auto_annotate.py  ->  make_dataset.py  ->  train.py  ->  webcam.py
(3 folders)     (or autolabel.py)     (YOLO dataset +        (train)       (live camera)
                                       data.yaml)
```

## 0. Install Python + dependencies (once)

Windows, from the project folder:

```bat
winget install -e --id Python.Python.312
```

Close and reopen the terminal after installing Python, then:

```bat
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

This installs CPU PyTorch, Ultralytics (YOLOv8), OpenCV and NumPy. There is no
GPU on this machine, so the CPU wheels are the right choice.

> On macOS/Linux the venv interpreter is `.venv/bin/python` instead of
> `.venv\Scripts\python.exe`.

## 1. Photos

Each object already has its photos in its folder:

| folder | photos |
|---|---|
| `rubiks 3x3/` | ~100 |
| `rubix 2x2/` | ~121 |
| `rubix-pyraminx/` | ~112 |

More variety (angle, distance, lighting, background) beats more photos. Keep
the whole cube inside the frame. To add more shots from the local camera:

```bat
.venv\Scripts\python.exe capture.py "rubix 2x2"
```

`SPACE` saves a photo, `n` switches class, `q` quits.

## 2. Annotate

Fully automatic (recommended first pass, no clicking):

```bat
.venv\Scripts\python.exe auto_annotate.py
```

It writes one YOLO box per photo to `labels_raw/<class>/<image>.txt`, using a
GrabCut proposal with a centered fallback. Re-run with `--all` to redo
everything, or `--class "rubix 2x2"` for a single folder.

Review / correct boxes by hand (optional but improves accuracy):

```bat
.venv\Scripts\python.exe autolabel.py
.venv\Scripts\python.exe autolabel.py "rubix 2x2"
.venv\Scripts\python.exe autolabel.py --all
```

The tool proposes a box; press **ENTER** to accept it or **drag** the mouse to
draw a correct one. `c` clear, `b` back, `q` quit. Progress is saved after
every image, so you can stop and resume.

## 3. Build the YOLO dataset + YAML

```bat
.venv\Scripts\python.exe make_dataset.py
```

This wires the 3 folders into a YOLO image dataset and writes the YAML:

```
dataset/images/{train,val}/   dataset/labels/{train,val}/
data.yaml                     <- nc: 3 + the 3 class names
dataset/data.yaml             <- identical copy
```

Split is 80/20 per class (`--val 0.2`). Unlabeled photos are skipped.

## 4. Train

```bat
.venv\Scripts\python.exe train.py
```

Defaults: YOLOv8n, 100 epochs, `imgsz 640`, batch 8, CPU, early stop after 25
stalled epochs. On this CPU that is slow (roughly 5–10 hours); it usually
early-stops before that. Weights land in `runs/rubix/weights/best.pt`. Watch
`mAP50` — above ~0.8 is a clean dataset.

Faster first run (about half the time, still plenty for cubes):

```bat
.venv\Scripts\python.exe train.py --epochs 60 --imgsz 480 --name rubix
```

Full run / variations:

```bat
.venv\Scripts\python.exe train.py --epochs 150 --imgsz 640 --batch 8 --name rubix_v2
```

A 1-epoch smoke test (a few minutes) is a good way to confirm everything is
wired before committing to a long run:

```bat
.venv\Scripts\python.exe train.py --epochs 1 --imgsz 320 --name smoke_test
```

## 5. Live camera detection (the demo)

Uses your local webcam (`--cam 0` by default; try `--cam 1` if that is wrong):

```bat
.venv\Scripts\python.exe webcam.py
.venv\Scripts\python.exe webcam.py --conf 0.6 --cam 0 --imgsz 480
```

A window opens and draws boxes **only** for the 3 trained classes. `s` saves a
snapshot to `snapshots/`, `q` quits.

Camera troubleshooting: if you see `MSMF ... can't grab frame`, close any app
using the camera (Teams, browser) and/or force the DirectShow backend:
`--backend dshow`. If there are several cameras (this laptop also has an IR
camera), pick the RGB one with `--cam 1`.

Single image / folder test:

```bat
.venv\Scripts\python.exe predict.py some_photo.jpg
.venv\Scripts\python.exe predict.py "rubix 2x2" --conf 0.6
```

Annotated copies are written to `predictions/`.

## Lab submission pipeline (YOLO11)

This repo also implements the graded lab: YOLO11 Nano, exactly 100 distinct
images per class, 70/20/10 split, test-set evaluation, Colab notebook.

```bash
.venv/bin/python prepare_submission.py --per-class 100   # custom_dataset/ + custom_dataset.zip
.venv/bin/python split_dataset.py                        # dataset_split/ + data.yaml (70/20/10)
.venv/bin/python train_yolo11.py                         # yolo11n, 50 epochs, 640, batch 8, seed 42
.venv/bin/python evaluate_test.py                        # test metrics -> results/test_metrics.json
.venv/bin/python make_report.py                          # REPORT.md with real numbers
.venv/bin/python export_results.py                       # object_detection_results.zip
```

| File | Purpose |
|---|---|
| `prepare_submission.py` | builds `custom_dataset/images,labels/<class>/` with 100 images each, removes exact duplicates, validates boxes, zips it |
| `split_dataset.py` | seeded per-class 70/20/10 split into `dataset_split/` |
| `train_yolo11.py` | fine-tunes `yolo11n.pt` with the spec defaults (50/15, 640/8, seed 42) |
| `evaluate_test.py` | held-out test metrics + annotated predictions |
| `make_report.py` | writes `REPORT.md` from the actual artifacts |
| `export_results.py` | bundles run artifacts into `object_detection_results.zip` |
| `YOLO11_Custom_Object_Detection.ipynb` | Colab version: upload ZIP → validate → split → train → evaluate → webcam → export |

Class IDs are fixed in `prepare_submission.py`'s `CLASS_MAP`
(`rubiks_3x3` = 0, `rubiks_2x2` = 1, `rubiks_pyraminx` = 2). Change the names
there — and in the notebook's `CLASSES` — but keep the order.

> The lab requires 100 **distinct** images per class. The raw folders contain
> many exact duplicate downloads; `prepare_submission.py` removes them and
> reports any shortfall, so capture more photos until it prints 100 per class.

## Notes

- Machine has no working GPU: everything runs on CPU. Keep `--imgsz 480` in
  `webcam.py` for a smooth preview.
- `make_dataset.py` owns the `dataset/` layout and both `data.yaml` files —
  never edit them by hand, rerun the script instead.
- Shaky detection? More varied photos beats more epochs. Re-label photos where
  the box included lots of background.
- Environment: `.venv` (Python 3.12 + CPU torch + ultralytics). Rebuild with the
  commands in step 0.
