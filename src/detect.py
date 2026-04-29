from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO

from yolo_helpers import as_source, ensure_directory, project_root


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run YOLO object detection on an image, video, folder, or webcam.")
    parser.add_argument("--source", default="assets/sample_bus.jpg", help="Image/video/folder path, URL, or webcam index such as 0.")
    parser.add_argument("--model", default="yolov8n.pt", help="YOLO model path or pretrained checkpoint name.")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold.")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size.")
    parser.add_argument("--show", action="store_true", help="Display live prediction window.")
    parser.add_argument("--save-txt", action="store_true", help="Save detections as YOLO-format text files.")
    parser.add_argument("--save-conf", action="store_true", help="Include confidence values in saved text labels.")
    parser.add_argument("--output", default="results/detect", help="Directory where detection outputs are saved.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = ensure_directory(project_root() / args.output)

    model = YOLO(args.model)
    model.predict(
        source=as_source(args.source),
        conf=args.conf,
        imgsz=args.imgsz,
        show=args.show,
        save=True,
        save_txt=args.save_txt,
        save_conf=args.save_conf,
        project=str(output_dir),
        name="predict",
        exist_ok=True,
    )

    print(f"Detection complete. Results saved to: {Path(output_dir, 'predict')}")


if __name__ == "__main__":
    main()

