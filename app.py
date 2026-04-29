from __future__ import annotations

import json
import time
from functools import lru_cache
from pathlib import Path
from typing import Generator

import cv2
from flask import Flask, Response, redirect, render_template_string, request, send_from_directory, url_for
from ultralytics import YOLO
from werkzeug.utils import secure_filename


ROOT = Path(__file__).resolve().parent
UPLOAD_DIR = ROOT / "web_outputs" / "uploads"
RESULT_DIR = ROOT / "web_outputs" / "results"
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MODEL_OPTIONS = ["yolov8n.pt", "yolov8s.pt"]

app = Flask(__name__)
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=3)
def get_model(model_name: str) -> YOLO:
    if model_name not in MODEL_OPTIONS:
        model_name = "yolov8n.pt"
    return YOLO(model_name)


PAGE = """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>VisionDetect | YOLO Dashboard</title>
  <style>
    :root {
      --bg: #f4f6f8;
      --panel: #ffffff;
      --text: #172033;
      --muted: #5f6b7a;
      --line: #d9e1ea;
      --accent: #0f766e;
      --accent-2: #2563eb;
      --warn-bg: #fff7ed;
      --warn-text: #7c2d12;
      --good-bg: #ecfdf5;
      --good-text: #064e3b;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: Arial, Helvetica, sans-serif;
      background: var(--bg);
      color: var(--text);
    }
    header {
      background: #101827;
      color: #fff;
      padding: 28px 24px;
    }
    .header-inner, main {
      width: min(1180px, calc(100% - 32px));
      margin: 0 auto;
    }
    .eyebrow {
      margin: 0 0 8px;
      color: #a7f3d0;
      font-size: 13px;
      font-weight: 700;
      letter-spacing: 0;
      text-transform: uppercase;
    }
    h1, h2, h3, p { margin-top: 0; }
    h1 { font-size: 34px; margin-bottom: 8px; }
    h2 { font-size: 20px; margin-bottom: 14px; }
    h3 { font-size: 16px; margin-bottom: 10px; }
    header p { color: #d4dae3; max-width: 760px; margin-bottom: 0; line-height: 1.5; }
    main {
      display: grid;
      gap: 20px;
      padding: 24px 0 42px;
    }
    .grid {
      display: grid;
      grid-template-columns: minmax(280px, 380px) 1fr;
      gap: 20px;
      align-items: start;
    }
    section, .panel {
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 18px;
    }
    form { display: grid; gap: 14px; }
    label { font-weight: 700; font-size: 14px; }
    input, select {
      width: 100%;
      border: 1px solid var(--line);
      border-radius: 6px;
      padding: 10px;
      background: #fff;
      color: var(--text);
    }
    .actions {
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      align-items: center;
    }
    button, .button {
      border: 0;
      border-radius: 6px;
      padding: 10px 14px;
      background: var(--accent);
      color: white;
      font-weight: 700;
      cursor: pointer;
      text-decoration: none;
      display: inline-block;
    }
    .button.secondary { background: var(--accent-2); }
    .button.light {
      background: #eef2f7;
      color: var(--text);
      border: 1px solid var(--line);
    }
    .muted { color: var(--muted); line-height: 1.5; }
    .stats {
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 12px;
      margin-top: 14px;
    }
    .stat {
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 12px;
      background: #f9fafb;
    }
    .stat strong {
      display: block;
      font-size: 24px;
      margin-bottom: 4px;
    }
    .notice {
      border-left: 4px solid #f59e0b;
      background: var(--warn-bg);
      color: var(--warn-text);
      padding: 10px 12px;
      border-radius: 6px;
      margin-bottom: 14px;
      line-height: 1.45;
    }
    .notice.success {
      border-left-color: var(--accent);
      background: var(--good-bg);
      color: var(--good-text);
    }
    .image-grid {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 16px;
    }
    .image-box {
      display: grid;
      gap: 8px;
    }
    img.preview {
      width: 100%;
      max-height: 560px;
      object-fit: contain;
      border: 1px solid var(--line);
      border-radius: 8px;
      background: #111827;
    }
    table {
      width: 100%;
      border-collapse: collapse;
      overflow: hidden;
      border-radius: 8px;
      border: 1px solid var(--line);
    }
    th, td {
      text-align: left;
      border-bottom: 1px solid var(--line);
      padding: 10px;
      font-size: 14px;
    }
    th { background: #f1f5f9; }
    tr:last-child td { border-bottom: 0; }
    code {
      background: #eef2f7;
      padding: 2px 5px;
      border-radius: 4px;
    }
    @media (max-width: 900px) {
      .grid, .image-grid, .stats { grid-template-columns: 1fr; }
      h1 { font-size: 26px; }
    }
  </style>
</head>
<body>
  <header>
    <div class="header-inner">
      <p class="eyebrow">YOLOv8 object detection</p>
      <h1>VisionDetect Dashboard</h1>
      <p>Upload images, inspect model predictions, compare before and after outputs, and run a live webcam detector from one browser app.</p>
    </div>
  </header>

  <main>
    <div class="grid">
      <section>
        <h2>Run Detection</h2>
        <form action="{{ url_for('upload_image') }}" method="post" enctype="multipart/form-data">
          <label for="image">Image</label>
          <input id="image" name="image" type="file" accept="image/*" required>

          <label for="model">Model</label>
          <select id="model" name="model">
            {% for option in model_options %}
              <option value="{{ option }}" {% if option == model_name %}selected{% endif %}>{{ option }}</option>
            {% endfor %}
          </select>

          <label for="conf">Confidence threshold</label>
          <input id="conf" name="conf" type="number" min="0.05" max="0.95" step="0.05" value="{{ conf }}">

          <button type="submit">Analyze Image</button>
        </form>

        <div class="stats">
          <div class="stat"><strong>{{ count }}</strong><span class="muted">Objects</span></div>
          <div class="stat"><strong>{{ class_count }}</strong><span class="muted">Classes</span></div>
          <div class="stat"><strong>{{ avg_conf }}%</strong><span class="muted">Avg. confidence</span></div>
        </div>
      </section>

      <section>
        <h2>Live Webcam</h2>
        <p class="muted">Use the laptop camera for real-time object detection. For best results, point the camera at real-world COCO objects such as a person, bottle, chair, laptop, car, bag, phone, or book.</p>
        <div class="actions">
          <a class="button secondary" href="{{ url_for('webcam') }}">Open Webcam Detection</a>
          {% if result_image %}
            <a class="button light" href="{{ url_for('web_output', folder='results', filename=result_image) }}" download>Download Output</a>
          {% endif %}
          {% if summary_file %}
            <a class="button light" href="{{ url_for('web_output', folder='results', filename=summary_file) }}" download>Download JSON</a>
          {% endif %}
        </div>
      </section>
    </div>

    {% if result_image %}
    <section>
      <h2>Detection Result</h2>
      {% if count == 0 %}
        <p class="notice">No objects were detected. This usually happens with drawings, icons, diagrams, or objects outside the COCO training classes. Try a real photo, lower the threshold, or train YOLO on your own dataset for those categories.</p>
      {% else %}
        <p class="notice success">{{ count }} object{{ '' if count == 1 else 's' }} detected across {{ class_count }} class{{ '' if class_count == 1 else 'es' }}.</p>
      {% endif %}

      <div class="image-grid">
        <div class="image-box">
          <h3>Original Upload</h3>
          <img class="preview" src="{{ url_for('web_output', folder='uploads', filename=original_image) }}" alt="Original uploaded image">
        </div>
        <div class="image-box">
          <h3>YOLO Output</h3>
          <img class="preview" src="{{ url_for('web_output', folder='results', filename=result_image) }}" alt="Detected output image">
        </div>
      </div>
    </section>

    <section>
      <h2>Prediction Details</h2>
      {% if detections %}
        <table>
          <thead>
            <tr>
              <th>#</th>
              <th>Class</th>
              <th>Confidence</th>
              <th>Bounding Box</th>
            </tr>
          </thead>
          <tbody>
            {% for item in detections %}
            <tr>
              <td>{{ loop.index }}</td>
              <td>{{ item.class_name }}</td>
              <td>{{ item.confidence_percent }}%</td>
              <td><code>{{ item.box }}</code></td>
            </tr>
            {% endfor %}
          </tbody>
        </table>
      {% else %}
        <p class="muted">No prediction rows to show for this upload.</p>
      {% endif %}
    </section>
    {% endif %}
  </main>
</body>
</html>
"""


WEBCAM_PAGE = """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Live Webcam Detection</title>
  <style>
    body { margin: 0; font-family: Arial, Helvetica, sans-serif; background: #f4f6f8; color: #172033; }
    header { padding: 18px 24px; background: #101827; color: #fff; display: flex; gap: 14px; align-items: center; justify-content: space-between; flex-wrap: wrap; }
    h1 { margin: 0; font-size: 24px; }
    a { background: #0f766e; color: #fff; text-decoration: none; padding: 10px 14px; border-radius: 6px; font-weight: 700; }
    main { width: min(1080px, calc(100% - 32px)); margin: 24px auto; }
    img { width: 100%; border-radius: 8px; border: 1px solid #d9e1ea; background: #111827; }
  </style>
</head>
<body>
  <header>
    <h1>Live Webcam Detection</h1>
    <a href="{{ url_for('home') }}">Back to Dashboard</a>
  </header>
  <main>
    <img src="{{ url_for('video_feed') }}" alt="Live webcam detection stream">
  </main>
</body>
</html>
"""


def allowed_file(filename: str) -> bool:
    return Path(filename).suffix.lower() in ALLOWED_EXTENSIONS


def clamp_confidence(value: str) -> float:
    try:
        confidence = float(value)
    except ValueError:
        confidence = 0.15
    return min(max(confidence, 0.05), 0.95)


def read_summary(summary_file: str | None) -> dict:
    if not summary_file:
        return {}
    path = RESULT_DIR / secure_filename(summary_file)
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


@app.route("/")
def home() -> str:
    summary = read_summary(request.args.get("summary"))
    detections = summary.get("detections", [])
    confidences = [item["confidence"] for item in detections]
    classes = {item["class_name"] for item in detections}
    avg_conf = round((sum(confidences) / len(confidences)) * 100, 1) if confidences else 0

    return render_template_string(
        PAGE,
        model_options=MODEL_OPTIONS,
        model_name=summary.get("model", "yolov8n.pt"),
        conf=summary.get("confidence_threshold", 0.15),
        original_image=summary.get("original_image"),
        result_image=summary.get("result_image"),
        summary_file=summary.get("summary_file"),
        detections=detections,
        count=len(detections),
        class_count=len(classes),
        avg_conf=avg_conf,
    )


@app.post("/upload")
def upload_image() -> Response | str:
    uploaded = request.files.get("image")
    model_name = request.form.get("model", "yolov8n.pt")
    conf = clamp_confidence(request.form.get("conf", "0.15"))

    if uploaded is None or uploaded.filename == "":
        return redirect(url_for("home"))

    if not allowed_file(uploaded.filename):
        return "Unsupported file type. Please upload jpg, jpeg, png, bmp, or webp.", 400

    original_name = secure_filename(uploaded.filename)
    timestamp = int(time.time() * 1000)
    input_name = f"{timestamp}_{original_name}"
    input_path = UPLOAD_DIR / input_name
    output_name = f"detected_{timestamp}_{Path(original_name).stem}.jpg"
    output_path = RESULT_DIR / output_name
    summary_name = f"summary_{timestamp}_{Path(original_name).stem}.json"
    summary_path = RESULT_DIR / summary_name

    uploaded.save(input_path)
    image = cv2.imread(str(input_path))
    if image is None:
        return "The uploaded file could not be read as an image.", 400

    model = get_model(model_name)
    results = model.predict(source=image, conf=conf, imgsz=640, verbose=False)
    result = results[0]
    annotated = result.plot()
    cv2.imwrite(str(output_path), annotated)

    detections = []
    names = result.names
    for box in result.boxes:
        class_id = int(box.cls[0].item())
        confidence = float(box.conf[0].item())
        xyxy = [round(float(value), 1) for value in box.xyxy[0].tolist()]
        detections.append(
            {
                "class_id": class_id,
                "class_name": names[class_id],
                "confidence": round(confidence, 4),
                "confidence_percent": round(confidence * 100, 1),
                "box": xyxy,
            }
        )

    summary = {
        "model": model_name,
        "confidence_threshold": conf,
        "original_image": input_name,
        "result_image": output_name,
        "summary_file": summary_name,
        "detections": detections,
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return redirect(url_for("home", summary=summary_name))


@app.route("/webcam")
def webcam() -> str:
    return render_template_string(WEBCAM_PAGE)


def generate_frames() -> Generator[bytes, None, None]:
    camera = cv2.VideoCapture(0)
    model = get_model("yolov8n.pt")
    try:
        while True:
            success, frame = camera.read()
            if not success:
                break

            results = model.predict(source=frame, conf=0.25, imgsz=640, verbose=False)
            annotated = results[0].plot()
            ok, buffer = cv2.imencode(".jpg", annotated)
            if ok:
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n"
    finally:
        camera.release()


@app.route("/video-feed")
def video_feed() -> Response:
    return Response(generate_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/web-outputs/<folder>/<filename>")
def web_output(folder: str, filename: str) -> Response:
    if folder not in {"uploads", "results"}:
        return Response("Invalid folder", status=400)
    directory = UPLOAD_DIR if folder == "uploads" else RESULT_DIR
    return send_from_directory(directory, filename)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
