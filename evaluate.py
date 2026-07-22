"""
Summarize model accuracy (mAP per class) and simulate manual-inspection
overhead reduction, for reporting purposes.

Usage:
    python evaluate.py --weights models/best.pt --data data/fabric_data.yaml \
        --log logs/inspection_log.csv --manual-sec-per-unit 4.0
"""

import argparse
import csv
from pathlib import Path

from ultralytics import YOLO


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate detection accuracy and simulated overhead reduction")
    p.add_argument("--weights", type=str, default="models/best.pt")
    p.add_argument("--data", type=str, default="data/fabric_data.yaml")
    p.add_argument("--device", type=str, default="0")
    p.add_argument("--log", type=str, default="logs/inspection_log.csv",
                    help="Inspection log produced by detect.py")
    p.add_argument("--manual-sec-per-unit", type=float, default=4.0,
                    help="Baseline: avg seconds a human inspector spends per fabric unit/frame")
    return p.parse_args()


def report_map(weights: str, data: str, device: str):
    model = YOLO(weights)
    metrics = model.val(data=data, device=device)

    print("=== Detection Accuracy ===")
    print(f"mAP50:    {metrics.box.map50:.4f}")
    print(f"mAP50-95: {metrics.box.map:.4f}")
    print(f"Precision (mean): {metrics.box.mp:.4f}")
    print(f"Recall (mean):    {metrics.box.mr:.4f}\n")

    print("Per-class mAP50-95:")
    for i, name in model.names.items():
        try:
            print(f"  {name:20s} {metrics.box.maps[i]:.4f}")
        except IndexError:
            pass


def report_overhead(log_path: str, manual_sec_per_unit: float):
    path = Path(log_path)
    if not path.exists():
        print(f"\nNo inspection log found at {log_path} — run detect.py first "
              f"to generate simulated throughput data.")
        return

    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))

    if not rows:
        print("\nInspection log is empty.")
        return

    frame_ids = sorted({int(r["frame_id"]) for r in rows})
    n_units = len(frame_ids)
    timestamps = sorted(float(r["timestamp"]) for r in rows)
    automated_wall_time = timestamps[-1] - timestamps[0]
    manual_time = n_units * manual_sec_per_unit

    reduction_pct = 100 * (1 - automated_wall_time / manual_time) if manual_time > 0 else 0

    print("\n=== Simulated Manual Inspection Overhead ===")
    print(f"Units inspected: {n_units}")
    print(f"Automated wall-clock time: {automated_wall_time:.1f}s")
    print(f"Manual baseline (@ {manual_sec_per_unit}s/unit): {manual_time:.1f}s")
    print(f"Overhead reduction: {reduction_pct:.1f}%")
    print("\nNote: manual baseline is a simulated/assumed rate, not a measured "
          "time-and-motion study. Calibrate --manual-sec-per-unit against real "
          "inspector data before citing this figure externally.")


def main():
    args = parse_args()
    if Path(args.weights).exists():
        report_map(args.weights, args.data, args.device)
    else:
        print(f"Weights not found at {args.weights} — skipping accuracy report.")
    report_overhead(args.log, args.manual_sec_per_unit)


if __name__ == "__main__":
    main()
