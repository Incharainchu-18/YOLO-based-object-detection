from __future__ import annotations

import argparse

from ultralytics import YOLO

from yolo_helpers import project_root


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a YOLO object detection model.")
    parser.add_argument("--data", default="data/custom_dataset.yaml", help="Dataset YAML path.")
    parser.add_argument("--model", default="yolov8n.pt", help="Starting model checkpoint.")
    parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs.")
    parser.add_argument("--imgsz", type=int, default=640, help="Training image size.")
    parser.add_argument("--batch", type=int, default=16, help="Batch size. Use -1 for auto batch.")
    parser.add_argument("--device", default=None, help="Device to use, for example cpu, 0, or 0,1.")
    parser.add_argument("--name", default="custom_yolov8", help="Training run name.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model = YOLO(args.model)

    train_args = {
        "data": str(project_root() / args.data),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "project": str(project_root() / "runs" / "detect"),
        "name": args.name,
        "exist_ok": True,
    }
    if args.device is not None:
        train_args["device"] = args.device

    model.train(**train_args)

    print("Training complete.")


if __name__ == "__main__":
    main()
