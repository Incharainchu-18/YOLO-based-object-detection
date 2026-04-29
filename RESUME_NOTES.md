# Resume Notes

## Project Title

YOLO-Based Real-Time Object Detection Web App

## Resume Bullet Points

- Built a Flask-based computer vision web application using YOLOv8 for object detection on uploaded images and live webcam streams.
- Integrated Ultralytics YOLO with OpenCV to generate annotated images, class labels, confidence scores, and bounding-box coordinates.
- Designed an interactive dashboard with image upload, confidence threshold control, model selection, original/output comparison, and downloadable prediction summaries.
- Implemented real-time webcam inference using frame-by-frame video streaming through Flask.
- Added training and evaluation scripts for custom YOLO-format datasets, including support for mAP, precision, and recall evaluation.

## Technical Skills Used

- Python
- Flask
- YOLOv8
- Ultralytics
- OpenCV
- PyTorch
- Object Detection
- Computer Vision
- Real-Time Video Processing

## Short Project Description

Developed a YOLOv8-powered object detection dashboard that detects and classifies objects from uploaded images and real-time webcam video. The app displays annotated outputs, prediction confidence, bounding boxes, and downloadable detection summaries.

## Important Note

The pretrained YOLOv8 model detects COCO dataset classes best, especially real-world photos of people, vehicles, animals, furniture, electronics, and common objects. For drawings, symbols, or custom classroom objects, train the model using a custom annotated dataset.

