# YOLO-Based Object Detection Project

This project implements an object detection system using YOLOv8. It can detect objects in images, videos, or a webcam stream, and it also includes training and evaluation scripts for custom datasets.

## Project Overview

YOLO, short for You Only Look Once, is a real-time object detection algorithm. Unlike two-stage detectors that first propose regions and then classify them, YOLO predicts bounding boxes and class probabilities in a single forward pass. This makes it fast enough for real-time applications while still providing strong accuracy.

This implementation uses the Ultralytics YOLOv8 PyTorch package because it provides:

- pretrained COCO models for quick testing
- training support for custom datasets
- validation metrics including mAP
- image, video, and webcam inference
- easy export options for deployment

## Folder Structure

```text
.
+-- data/
|   +-- custom_dataset.yaml
+-- results/
|   +-- .gitkeep
+-- runs/
|   +-- .gitkeep
+-- src/
|   +-- detect.py
|   +-- download_sample.py
|   +-- evaluate.py
|   +-- train.py
|   +-- yolo_helpers.py
+-- .gitignore
+-- requirements.txt
+-- README.md
```

## Setup

Create a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
pip install -r requirements.txt
```

## Quick Demo With a Pretrained YOLO Model

Download a sample image:

```powershell
python src/download_sample.py
```

Run object detection:

```powershell
python src/detect.py --source assets/sample_bus.jpg
```

The output image will be saved in `results/detect/`.

## Web App Demo

This project also includes a browser-based YOLO dashboard. It supports image upload detection, live webcam detection, prediction summaries, and downloadable outputs.

Run the app:

```powershell
python app.py
```

Then open this link in your browser:

```text
http://127.0.0.1:5000
```

Web app features:

- upload an image and compare original vs detected output
- choose the confidence threshold
- view detected object names, confidence scores, and bounding boxes
- download the output image
- download a JSON prediction summary
- open real-time webcam detection
- save uploaded and detected images under `web_outputs/`

You can also run detection on a webcam:

```powershell
python src/detect.py --source 0 --show
```

Or on a video:

```powershell
python src/detect.py --source path/to/video.mp4
```

## Dataset

The recommended dataset for this project is COCO because YOLO models are commonly benchmarked on it. For a smaller custom project, you can use a dataset exported in YOLO format from Roboflow, CVAT, LabelImg, or another annotation tool.

Expected YOLO dataset format:

```text
dataset/
+-- images/
|   +-- train/
|   +-- val/
+-- labels/
    +-- train/
    +-- val/
```

Each label file should have the same base filename as its image. Label rows must use this format:

```text
class_id x_center y_center width height
```

The coordinates are normalized between 0 and 1.

Edit `data/custom_dataset.yaml` so it points to your dataset path and class names.

## Training

Train YOLOv8 on a custom dataset:

```powershell
python src/train.py --data data/custom_dataset.yaml --model yolov8n.pt --epochs 50 --imgsz 640
```

Recommended model choices:

- `yolov8n.pt`: fastest and lightest, good for laptops and demos
- `yolov8s.pt`: better accuracy with moderate speed
- `yolov8m.pt` or larger: stronger accuracy, needs more compute

Training outputs are saved under `runs/detect/`.

## Evaluation

Evaluate a trained or pretrained model:

```powershell
python src/evaluate.py --model yolov8n.pt --data coco8.yaml
```

For a custom trained model:

```powershell
python src/evaluate.py --model runs/detect/train/weights/best.pt --data data/custom_dataset.yaml
```

The script reports common detection metrics:

- mAP50: mean Average Precision at IoU 0.50
- mAP50-95: mean Average Precision averaged from IoU 0.50 to 0.95
- precision: percentage of predicted detections that are correct
- recall: percentage of ground-truth objects detected

## Methodology

1. Environment setup  
   Python, OpenCV, PyTorch, and Ultralytics YOLO were installed.

2. Data acquisition  
   COCO can be used for pretrained detection and benchmarking. A custom YOLO-format dataset can also be used by editing `data/custom_dataset.yaml`.

3. Model selection  
   YOLOv8 was selected because it is easy to train, has strong pretrained checkpoints, and supports real-time object detection.

4. Training  
   The model is trained using bounding-box labels in YOLO format. Input images are resized to the selected image size, usually 640 pixels.

5. Evaluation  
   Model performance is evaluated with mAP, precision, and recall using the validation split.

6. Inference  
   The trained or pretrained model is used to detect objects in images, videos, or webcam streams.

## Challenges Faced

- Object detection needs accurately annotated bounding boxes.
- Larger models improve accuracy but require more memory and training time.
- Small objects and crowded scenes are harder to detect.
- Lighting, blur, occlusion, and unusual camera angles can reduce performance.

## Insights Gained

- YOLO is well suited for real-time applications because it performs localization and classification in one pass.
- Dataset quality has a major effect on detection accuracy.
- mAP gives a better performance picture than simple accuracy because object detection must evaluate both class prediction and bounding-box overlap.
- A lightweight model like YOLOv8n is excellent for demonstrations, while larger models are better for accuracy-focused tasks.

## Submission Checklist

- Source code for detection, training, and evaluation
- Dataset configuration file
- README report explaining approach, dataset, challenges, and results
- Screenshots or output images from `results/detect/`
- Trained model weights if custom training was performed
