"""
Train a YOLOv8 model for fabric defect detection.

Usage:
    python train.py --data data/fabric_data.yaml --epochs 100 --model yolov8s.pt

After training, metrics (mAP50, mAP50-95, precision, recall per class) are
written to runs/detect/train*/results.csv and results.png by Ultralytics
automatically. Use evaluate.py to summarize them for a report/resume line.
"""

import argparse
from pathlib import Path
from ultralytics import YOLO


def parse_args():
    p = argparse.ArgumentParser(description="Train YOLOv8 fabric defect detector")
    p.add_argument("--data", type=str, default="data/fabric_data.yaml",
                    help="Path to dataset YAML")
    p.add_argument("--model", type=str, default="yolov8s.pt",
                    help="Base checkpoint: yolov8n.pt (fastest) ... yolov8x.pt (most accurate)")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", type=str, default="0",
                    help="'0' for first GPU, 'cpu' for CPU-only")
    p.add_argument("--patience", type=int, default=20,
                    help="Early stopping patience (epochs with no improvement)")
    p.add_argument("--project", type=str, default="runs/detect")
    p.add_argument("--name", type=str, default="fabric_defect_train")
    p.add_argument("--resume", action="store_true", help="Resume last run")
    return p.parse_args()


def main():
    args = parse_args()

    if not Path(args.data).exists():
        raise FileNotFoundError(
            f"Dataset config not found at {args.data}. "
            f"Point --data at your fabric_data.yaml (see data/ for the template)."
        )

    model = YOLO(args.model)

    results = model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        patience=args.patience,
        project=args.project,
        name=args.name,
        resume=args.resume,
        # Augmentations tuned for fabric texture (subtle, low-contrast defects):
        hsv_h=0.01,      # slight hue jitter — fabric color shouldn't shift much
        hsv_s=0.4,
        hsv_v=0.3,
        degrees=5,       # small rotation — camera/fabric alignment varies slightly
        translate=0.1,
        scale=0.3,
        fliplr=0.5,
        flipud=0.2,       # fabric often has no fixed "up", unlike natural images
        mosaic=1.0,
        mixup=0.0,        # avoid blending defects into non-defect regions
    )

    # Run validation explicitly to print final mAP summary
    metrics = model.val(data=args.data, device=args.device)
    print("\n=== Final Validation Metrics ===")
    print(f"mAP50:    {metrics.box.map50:.4f}")
    print(f"mAP50-95: {metrics.box.map:.4f}")
    print(f"Precision (mean): {metrics.box.mp:.4f}")
    print(f"Recall (mean):    {metrics.box.mr:.4f}")

    best_weights = Path(args.project) / args.name / "weights" / "best.pt"
    print(f"\nBest weights saved to: {best_weights}")


if __name__ == "__main__":
    main()
