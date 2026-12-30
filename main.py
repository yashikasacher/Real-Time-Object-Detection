"""
REAL-TIME OBJECT DETECTION SYSTEM
Individual computer vision project

Run:
    python main.py
    python main.py --source 1
    python main.py --source path/to/video.mp4
    python main.py --source path/to/image.jpg

Keyboard controls:
    q / ESC : quit
    s       : save a screenshot
    + / -   : increase / decrease confidence threshold
"""
from __future__ import annotations

import argparse
import time
from collections import Counter, deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


WINDOW_NAME = "Real-Time Object Detection"


def parse_args():
    parser = argparse.ArgumentParser(description="Real-time object detection using YOLO and OpenCV.")
    parser.add_argument("--source", default="0",
                        help="Camera index (0, 1, ...) or path to an image/video.")
    parser.add_argument("--model", default="yolov8n.pt",
                        help="Ultralytics model weights. Default: yolov8n.pt")
    parser.add_argument("--confidence", type=float, default=0.35,
                        help="Minimum confidence threshold, from 0 to 1. Default: 0.35")
    parser.add_argument("--imgsz", type=int, default=640,
                        help="Inference image size. Default: 640")
    parser.add_argument("--device", default=None,
                        help="Optional inference device, e.g. cpu or 0. Leave unset for automatic selection.")
    return parser.parse_args()


def parse_source(source_text: str):
    """Convert numeric source strings to camera indices; otherwise keep file path."""
    if source_text.isdigit():
        return int(source_text)
    return source_text


def draw_hud(frame, fps, object_count, class_counts, confidence, inference_ms):
    """Draw a compact status panel on the frame."""
    overlay = frame.copy()
    panel_w, panel_h = 310, 112
    cv2.rectangle(overlay, (12, 12), (12 + panel_w, 12 + panel_h), (20, 25, 35), -1)
    cv2.addWeighted(overlay, 0.78, frame, 0.22, 0, frame)

    lines = [
        ("REAL-TIME OBJECT DETECTION", (255, 255, 255), 0.55),
        (f"FPS: {fps:.1f}   Inference: {inference_ms:.1f} ms", (120, 230, 255), 0.48),
        (f"Objects detected: {object_count}", (130, 255, 160), 0.48),
        (f"Confidence threshold: {confidence:.2f}", (230, 230, 230), 0.43),
    ]
    y = 37
    for text, color, scale in lines:
        cv2.putText(frame, text, (24, y), cv2.FONT_HERSHEY_SIMPLEX,
                    scale, color, 1, cv2.LINE_AA)
        y += 25

    # Show up to three class counts in a small footer.
    if class_counts:
        summary = " | ".join(f"{name}: {count}" for name, count in class_counts.most_common(3))
        cv2.putText(frame, summary[:75], (18, frame.shape[0] - 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)


def annotate_detections(frame, result, names):
    """Draw bounding boxes and labels; return object and per-class counts."""
    class_counter = Counter()
    object_count = 0

    if result.boxes is None:
        return frame, object_count, class_counter

    for box in result.boxes:
        xyxy = box.xyxy[0].cpu().numpy().astype(int)
        x1, y1, x2, y2 = xyxy.tolist()
        score = float(box.conf[0].cpu().item())
        class_id = int(box.cls[0].cpu().item())
        label_name = names.get(class_id, str(class_id)) if isinstance(names, dict) else names[class_id]
        label = f"{label_name} {score:.2f}"

        # Stable colour per class.
        color = (
            int((37 * (class_id + 3)) % 180 + 60),
            int((17 * (class_id + 7)) % 180 + 60),
            int((29 * (class_id + 11)) % 180 + 60),
        )
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        label_top = max(0, y1 - th - baseline - 8)
        cv2.rectangle(frame, (x1, label_top), (x1 + tw + 8, y1), color, -1)
        cv2.putText(frame, label, (x1 + 4, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (255, 255, 255), 2, cv2.LINE_AA)

        object_count += 1
        class_counter[label_name] += 1

    return frame, object_count, class_counter


def run_image(model, source, confidence, imgsz, device):
    image = cv2.imread(str(source))
    if image is None:
        raise FileNotFoundError(f"Could not read image: {source}")
    kwargs = {"conf": confidence, "imgsz": imgsz, "verbose": False}
    if device:
        kwargs["device"] = device
    start = time.perf_counter()
    results = model.predict(image, **kwargs)
    inference_ms = (time.perf_counter() - start) * 1000
    frame, count, class_counts = annotate_detections(image.copy(), results[0], model.names)
    draw_hud(frame, 0.0, count, class_counts, confidence, inference_ms)
    cv2.imshow(WINDOW_NAME, frame)
    print(f"\nImage: {source}")
    print(f"Objects detected: {count}")
    for name, number in class_counts.items():
        print(f"  {name}: {number}")
    print("Press any key in the image window to close.")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def run_video_or_camera(model, source, confidence, imgsz, device):
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open source {source!r}. Check the camera index, camera permissions, "
            "or video path. Try --source 1 if another app is using camera 0."
        )

    fps_samples = deque(maxlen=30)
    frame_number = 0
    saved_dir = Path("outputs")
    saved_dir.mkdir(exist_ok=True)
    print("\nLive detection started.")
    print("Controls: q/ESC = quit | s = save screenshot | + or - = adjust confidence")
    print("If the camera window is black, close other apps that may be using the webcam.")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Video stream ended or a frame could not be read.")
                break

            frame_number += 1
            start = time.perf_counter()
            kwargs = {"conf": confidence, "imgsz": imgsz, "verbose": False}
            if device:
                kwargs["device"] = device
            result = model.predict(frame, **kwargs)[0]
            inference_ms = (time.perf_counter() - start) * 1000

            frame, count, class_counts = annotate_detections(frame, result, model.names)
            elapsed = max(time.perf_counter() - start, 1e-6)
            fps_samples.append(1.0 / elapsed)
            fps = sum(fps_samples) / len(fps_samples)
            draw_hud(frame, fps, count, class_counts, confidence, inference_ms)

            cv2.imshow(WINDOW_NAME, frame)
            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), 27):
                break
            elif key == ord("s"):
                filename = saved_dir / f"detection_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
                cv2.imwrite(str(filename), frame)
                print(f"Screenshot saved: {filename}")
            elif key in (ord("+"), ord("=")):
                confidence = min(0.95, confidence + 0.05)
                print(f"Confidence threshold: {confidence:.2f}")
            elif key in (ord("-"), ord("_")):
                confidence = max(0.05, confidence - 0.05)
                print(f"Confidence threshold: {confidence:.2f}")
    finally:
        cap.release()
        cv2.destroyAllWindows()


def main():
    args = parse_args()
    if not 0.0 <= args.confidence <= 1.0:
        raise ValueError("--confidence must be between 0 and 1.")

    print("=" * 62)
    print("REAL-TIME OBJECT DETECTION SYSTEM")
    print("=" * 62)
    print(f"Loading model: {args.model}")
    print("On first run, Ultralytics may download the pretrained weights.")
    model = YOLO(args.model)
    print("Model loaded successfully.")

    source = parse_source(args.source)
    if isinstance(source, str) and Path(source).suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
        run_image(model, source, args.confidence, args.imgsz, args.device)
    else:
        run_video_or_camera(model, source, args.confidence, args.imgsz, args.device)


if __name__ == "__main__":
    main()
