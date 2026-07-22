"""
Real-time fabric defect detection using a trained YOLOv8 model + OpenCV.

Supports:
  - Live webcam / line-scan camera feed
  - Video file
  - Folder of images (batch inspection)

Logs every detection to logs/inspection_log.csv and prints a running
"inspection overhead" estimate: time saved vs. a manual inspection baseline.

Usage:
  Webcam:      python detect.py --source 0
  Video file:  python detect.py --source path/to/line_video.mp4
  Image dir:   python detect.py --source path/to/images/ --save
"""

import argparse
import csv
import time
from pathlib import Path

import cv2
from ultralytics import YOLO

# Assumed average time a human inspector spends per unit of fabric (seconds).
# Calibrate this against your own manual-inspection time-and-motion study.
MANUAL_INSPECTION_SEC_PER_FRAME = 4.0


def parse_args():
    p = argparse.ArgumentParser(description="Real-time fabric defect detection")
    p.add_argument("--weights", type=str, default="models/best.pt",
                    help="Path to trained YOLOv8 weights")
    p.add_argument("--source", type=str, default="0",
                    help="0 for webcam, or path to video file / image folder")
    p.add_argument("--conf", type=float, default=0.35, help="Confidence threshold")
    p.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--device", type=str, default="0")
    p.add_argument("--save", action="store_true", help="Save annotated frames/video")
    p.add_argument("--out-dir", type=str, default="runs/inference")
    p.add_argument("--log", type=str, default="logs/inspection_log.csv")
    p.add_argument("--no-display", action="store_true",
                    help="Run headless (e.g. on a server), skip cv2.imshow")
    return p.parse_args()


def init_log(log_path: Path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not log_path.exists()
    f = open(log_path, "a", newline="")
    writer = csv.writer(f)
    if is_new:
        writer.writerow(["timestamp", "frame_id", "class", "confidence",
                          "x1", "y1", "x2", "y2"])
    return f, writer


def main():
    args = parse_args()
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    log_file, log_writer = init_log(Path(args.log))

    model = YOLO(args.weights)

    # source can be an int (webcam index) as a string
    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open source: {args.source}")

    writer = None
    if args.save:
        fps = cap.get(cv2.CAP_PROP_FPS) or 20
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        out_path = str(Path(args.out_dir) / "annotated_output.mp4")
        writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    frame_id = 0
    total_defects = 0
    inference_times = []
    t_start = time.time()

    print("Press 'q' to quit.")
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        t0 = time.time()
        results = model.predict(
            frame, conf=args.conf, iou=args.iou, imgsz=args.imgsz,
            device=args.device, verbose=False,
        )[0]
        inference_times.append(time.time() - t0)

        annotated = results.plot()  # BGR frame with boxes/labels drawn

        for box in results.boxes:
            cls_id = int(box.cls.item())
            conf = float(box.conf.item())
            x1, y1, x2, y2 = [round(v, 1) for v in box.xyxy[0].tolist()]
            cls_name = model.names[cls_id]
            log_writer.writerow([time.time(), frame_id, cls_name, round(conf, 3),
                                  x1, y1, x2, y2])
            total_defects += 1

        # Live overlay: FPS + running throughput vs. manual baseline
        elapsed = time.time() - t_start
        avg_infer_ms = (sum(inference_times) / len(inference_times)) * 1000
        fps_live = 1000 / avg_infer_ms if avg_infer_ms > 0 else 0
        manual_time_est = frame_id * MANUAL_INSPECTION_SEC_PER_FRAME
        overhead_reduction = (
            100 * (1 - elapsed / manual_time_est) if manual_time_est > 0 else 0
        )

        cv2.putText(annotated, f"FPS: {fps_live:.1f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(annotated, f"Defects found: {total_defects}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(annotated, f"Est. overhead reduction: {overhead_reduction:.0f}%",
                    (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        if writer is not None:
            writer.write(annotated)
        if not args.no_display:
            cv2.imshow("Fabric Defect Detection", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        frame_id += 1

    cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()
    log_file.close()

    print("\n=== Run Summary ===")
    print(f"Frames processed: {frame_id}")
    print(f"Total defects logged: {total_defects}")
    if inference_times:
        print(f"Avg inference time: {sum(inference_times)/len(inference_times)*1000:.1f} ms/frame")
    print(f"Log written to: {args.log}")


if __name__ == "__main__":
    main()
