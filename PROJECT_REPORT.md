# YOLO-Based Object Detection Project Report

## 1. Introduction

The goal of this project is to build an object detection system using YOLO. Object detection is different from image classification because it identifies both the category and the location of each object in an image or video frame.

YOLO is suitable for this task because it performs object localization and classification in a single pass through the neural network. This makes it much faster than older multi-stage detection methods and useful for real-time applications such as traffic monitoring, surveillance, robotics, and assistive vision systems.

## 2. Tools and Libraries

The project uses the following tools:

- Python for implementation
- Ultralytics YOLOv8 for model training, validation, and inference
- PyTorch as the deep learning backend
- OpenCV for image and video handling
- COCO-pretrained YOLO weights for quick object detection

## 3. Dataset

For a quick demonstration, the system can use pretrained YOLOv8 weights trained on the COCO dataset. COCO contains many everyday object categories such as person, car, bus, bicycle, dog, chair, bottle, and laptop.

For custom training, the project includes `data/custom_dataset.yaml`. The dataset should be arranged in YOLO format with separate image and label folders for training and validation.

## 4. YOLO Model Selection

YOLOv8 was selected for this project because it is easy to use, actively used in practical computer vision projects, and supports detection, training, validation, and export from one package.

The recommended default model is `yolov8n.pt`. It is the nano version of YOLOv8, so it is lightweight and works well for demonstrations on normal laptops. For better accuracy, `yolov8s.pt` or `yolov8m.pt` can be used if more computing power is available.

## 5. Implementation

The project contains four main scripts:

- `src/download_sample.py`: downloads a sample image for testing
- `src/detect.py`: runs object detection on images, videos, folders, or webcam streams
- `src/train.py`: trains YOLO on a custom dataset
- `src/evaluate.py`: evaluates the model and reports mAP, precision, and recall
- `app.py`: starts a web app for image upload detection and live webcam detection

The detection script loads a YOLO model, accepts a source path or webcam index, applies the model, and saves annotated output images or videos.

The web app provides a user-friendly interface. Users can upload an image, select a confidence threshold, and view the annotated detection output in the browser. It also has a webcam page that streams frames from the laptop camera, runs YOLO on each frame, and displays the live annotated video feed.

## 6. Training Process

To train on a custom dataset, the dataset YAML file must define:

- dataset root path
- training image folder
- validation image folder
- class names

The model can then be trained using:

```powershell
python src/train.py --data data/custom_dataset.yaml --model yolov8n.pt --epochs 50 --imgsz 640
```

The best trained model is saved in the training run folder under `runs/detect/`.

## 7. Evaluation Metrics

The project evaluates model performance using:

- Precision: how many predicted objects are correct
- Recall: how many real objects were detected
- mAP50: mean Average Precision at IoU threshold 0.50
- mAP50-95: mean Average Precision averaged across multiple IoU thresholds

mAP is important because object detection must measure both correct class prediction and bounding-box localization quality.

## 8. Challenges

Some common challenges in object detection are:

- collecting enough training images
- creating accurate bounding-box annotations
- detecting small or partially hidden objects
- balancing accuracy and speed
- avoiding overfitting on small datasets

## 9. Results and Expected Output

When running the pretrained model on a sample image, the system should draw bounding boxes around detected objects and label them with class names and confidence scores. Output files are saved under `results/detect/predict/`.

If a custom dataset is trained, the final result should include validation metrics and the best model weights from the training run.

## 10. Conclusion

This project demonstrates a complete YOLO-based object detection workflow. It covers setup, pretrained inference, custom dataset configuration, model training, and performance evaluation. YOLO is effective for this task because it combines speed and accuracy, making it useful for real-world computer vision applications.
