from __future__ import annotations

import argparse

from ultralytics import YOLO

from yolo_helpers import print_metrics, project_root


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a YOLO object detection model with mAP metrics.")
    parser.add_argument("--model", default="yolov8n.pt", help="Model checkpoint to evaluate.")
    parser.add_argument("--data", default="coco8.yaml", help="Dataset YAML path. Use coco8.yaml for a small built-in demo.")
    parser.add_argument("--imgsz", type=int, default=640, help="Validation image size.")
    parser.add_argument("--batch", type=int, default=16, help="Validation batch size.")
    parser.add_argument("--device", default=None, help="Device to use, for example cpu or 0.")
    return parser.parse_args()


def resolve_data_path(data: str) -> str:
    data_path = project_root() / data
    if data_path.exists():
        return str(data_path)
    return data


def main() -> None:
    args = parse_args()
    model = YOLO(args.model)
    val_args = {
        "data": resolve_data_path(args.data),
        "imgsz": args.imgsz,
        "batch": args.batch,
        "project": str(project_root() / "runs" / "detect"),
        "name": "validation",
        "exist_ok": True,
    }
    if args.device is not None:
        val_args["device"] = args.device

    metrics = model.val(**val_args)
    print_metrics(metrics)


if __name__ == "__main__":
    main()
