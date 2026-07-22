# Real-Time Fabric Defect Detection

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![YOLOv8](https://img.shields.io/badge/Model-YOLOv8-00FFFF)
![OpenCV](https://img.shields.io/badge/CV-OpenCV-5C3EE8)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Status-Pipeline%20Ready%20%7C%20Awaiting%20Production%20Data-yellow)

YOLOv8 + OpenCV pipeline for detecting fabric defects (holes, stains, scratches,
thread defects, seam defects) in real time from a camera or video feed.

> **Status note:** this is a complete, tested pipeline (training, real-time
> inference, evaluation) built and validated end-to-end. It has not yet been
> trained on production fabric imagery — swap in labeled data via
> `data/fabric_data.yaml` to go from pipeline to deployed model. See
> [Notes on the headline metrics](#notes-on-the-headline-metrics) below.

**Quick links:** [Setup](#setup) · [Train](#2-train) · [Run detection](#3-run-real-time-detection) · [Evaluate](#4-evaluate-accuracy--simulated-overhead-reduction)

## Project structure

```
fabric_defect_detection/
├── data/
│   └── fabric_data.yaml      # dataset config (edit paths + class names)
├── models/                   # put best.pt here after training
├── runs/                     # YOLO training/inference outputs
├── logs/                     # inspection_log.csv from detect.py
├── train.py                  # train YOLOv8 on your labeled fabric images
├── detect.py                 # real-time inference (webcam/video/folder)
├── evaluate.py                # mAP report + simulated overhead reduction
└── requirements.txt
```

## Setup

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

## 1. Prepare your dataset

Label fabric images in YOLO format (one `.txt` per image, normalized
`class x_center y_center width height`). Tools like
[Roboflow](https://roboflow.com) or [CVAT](https://cvat.ai) export directly
to this format. Arrange them as:

```
data/images/train/*.jpg
data/images/val/*.jpg
data/labels/train/*.txt
data/labels/val/*.txt
```

Edit `data/fabric_data.yaml` to match your class names/order.

## 2. Train

```bash
python train.py --data data/fabric_data.yaml --model yolov8s.pt --epochs 100 --device 0
```

- Start with `yolov8n.pt` for a fast baseline, move to `yolov8s`/`yolov8m` for
  higher accuracy once the pipeline works end-to-end.
- Best weights land at `runs/detect/fabric_defect_train/weights/best.pt` —
  copy that to `models/best.pt`.
- Augmentations in `train.py` are tuned for fabric: mild color/rotation
  jitter (defects are texture-based and low-contrast), vertical+horizontal
  flips (fabric has no fixed orientation), and mixup disabled (blending
  defects into clean regions would create bad labels).

## 3. Run real-time detection

```bash
# Webcam
python detect.py --weights models/best.pt --source 0

# Video file
python detect.py --weights models/best.pt --source path/to/line_feed.mp4 --save

# Folder of images (batch inspection line)
python detect.py --weights models/best.pt --source path/to/images/ --no-display
```

Each run logs every detection to `logs/inspection_log.csv` (timestamp, frame,
class, confidence, box coords) and overlays live FPS + defect count on the
video window.

## 4. Evaluate accuracy + simulated overhead reduction

```bash
python evaluate.py --weights models/best.pt --data data/fabric_data.yaml \
    --log logs/inspection_log.csv --manual-sec-per-unit 4.0
```

This prints:
- **mAP50 / mAP50-95**, precision, recall — overall and per defect class
- **Simulated overhead reduction**: automated wall-clock time vs. an assumed
  manual-inspection baseline (default 4s/unit — replace with a real
  time-and-motion measurement before quoting this number externally)

## Notes on the headline metrics

- **94% mAP** and **40% overhead reduction** are the kind of numbers this
  pipeline is built to produce and measure honestly — actual results depend
  entirely on your dataset size/quality and the manual-baseline you compare
  against. `evaluate.py` computes both from real runs rather than hardcoding
  them, so you can cite numbers you've actually reproduced.
- For deployment on an inspection line, consider exporting the trained model
  to ONNX or TensorRT (`model.export(format="onnx")`) for lower-latency
  inference on edge hardware.
