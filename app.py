
import os
import socket
import threading
import time
import uuid
import webbrowser
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, Response, jsonify, render_template, request, send_from_directory, url_for
from ultralytics import YOLO
from werkzeug.utils import secure_filename


# =========================================================
# PATHS
# =========================================================
BASE_DIR = Path(__file__).resolve().parent
TEMPLATES_DIR = BASE_DIR / "templates"
STATIC_DIR = BASE_DIR / "static"
UPLOAD_DIR = BASE_DIR / "uploads"
RESULT_DIR = BASE_DIR / "outputs"
MODELS_DIR = BASE_DIR / "models"

for folder in [TEMPLATES_DIR, STATIC_DIR / "css", STATIC_DIR / "js", UPLOAD_DIR, RESULT_DIR, MODELS_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

YOLO_CUSTOM_PATH = MODELS_DIR / "best.pt"
YOLO_LOCAL_PATH = MODELS_DIR / "yolo11n.pt"
YUNET_PATH = MODELS_DIR / "face_detection_yunet_2023mar.onnx"

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "bmp", "webp", "mp4", "avi", "mov", "mkv", "webm"}
IMAGE_EXTENSIONS = {"jpg", "jpeg", "png", "bmp", "webp"}
VIDEO_EXTENSIONS = {"mp4", "avi", "mov", "mkv", "webm"}


# =========================================================
# APP
# =========================================================
app = Flask(__name__, template_folder=str(TEMPLATES_DIR), static_folder=str(STATIC_DIR))
app.config["MAX_CONTENT_LENGTH"] = 700 * 1024 * 1024  # 700 MB


# =========================================================
# STATE
# =========================================================
yolo_model = None
face_detector = None
model_name = ""
model_message = ""

camera = None
camera_running = False
camera_paused = False
tracking_enabled = True
last_camera_frame = None

uploaded_items = {}
jobs = {}
infer_lock = threading.Lock()


# =========================================================
# HELPERS
# =========================================================
def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def file_ext(filename: str) -> str:
    return filename.rsplit(".", 1)[1].lower()


def is_image(filename: str) -> bool:
    return file_ext(filename) in IMAGE_EXTENSIONS


def is_video(filename: str) -> bool:
    return file_ext(filename) in VIDEO_EXTENSIONS


def stamped_name(prefix: str, filename: str) -> str:
    safe = secure_filename(filename)
    return f"{prefix}_{int(time.time())}_{safe}"


def create_job_record(filename: str) -> str:
    job_id = uuid.uuid4().hex[:12]
    jobs[job_id] = {
        "job_id": job_id,
        "status": "queued",
        "progress": 0,
        "message": "Navbatga qo‘yildi",
        "output_file": None,
        "preview_stream_url": None,
        "download_url": None,
        "summary": {
            "objects": {},
            "faces": 0,
            "total_objects": 0,
            "frames_processed": 0,
        },
        "source_file": filename,
        "error": None,
    }
    return job_id


def update_job(job_id: str, **kwargs):
    if job_id in jobs:
        jobs[job_id].update(kwargs)


def load_yolo_model():
    global model_name, model_message

    if YOLO_CUSTOM_PATH.exists():
        model_name = "best.pt"
        model_message = "Custom model ishlatilmoqda: models/best.pt"
        return YOLO(str(YOLO_CUSTOM_PATH))

    if YOLO_LOCAL_PATH.exists():
        model_name = "yolo11n.pt"
        model_message = "Fallback YOLO modeli ishlatilmoqda: models/yolo11n.pt"
        return YOLO(str(YOLO_LOCAL_PATH))

    model_name = "yolo11n.pt (auto)"
    model_message = (
        "Local yolo11n.pt topilmadi. Internet mavjud bo‘lsa Ultralytics modelni "
        "avtomatik yuklaydi. Tez va barqaror ish uchun models/yolo11n.pt joylang."
    )
    return YOLO("yolo11n.pt")


def load_face_model():
    global model_message

    if not hasattr(cv2, "FaceDetectorYN"):
        model_message += " | OpenCV FaceDetectorYN mavjud emas. opencv-contrib-python kerak."
        return None

    if not YUNET_PATH.exists():
        model_message += " | YuNet modeli topilmadi: models/face_detection_yunet_2023mar.onnx"
        return None

    try:
        detector = cv2.FaceDetectorYN.create(
            str(YUNET_PATH),
            "",
            (320, 320),
            0.75,
            0.3,
            5000
        )
        model_message += " | YuNet face detector tayyor."
        return detector
    except Exception as e:
        model_message += f" | YuNet yuklash xatosi: {e}"
        return None


def init_models():
    global yolo_model, face_detector
    yolo_model = load_yolo_model()
    face_detector = load_face_model()


def count_objects(boxes, names) -> dict:
    counts = {}
    if boxes is None:
        return counts
    for box in boxes:
        cls_id = int(box.cls[0])
        label = names.get(cls_id, str(cls_id)) if isinstance(names, dict) else names[cls_id]
        counts[label] = counts.get(label, 0) + 1
    return counts


def draw_summary(frame: np.ndarray, object_counts: dict, face_count: int) -> np.ndarray:
    overlay = frame.copy()
    h, w = frame.shape[:2]
    panel_h = 50
    cv2.rectangle(overlay, (0, 0), (w, panel_h), (8, 18, 34), -1)
    frame = cv2.addWeighted(overlay, 0.86, frame, 0.14, 0)

    parts = [f"{k}: {v}" for k, v in sorted(object_counts.items(), key=lambda item: (-item[1], item[0]))]
    if not parts:
        parts = ["Obyekt topilmadi"]
    parts.append(f"face: {face_count}")
    text = " | ".join(parts)
    cv2.putText(frame, text[:170], (14, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.70, (255, 255, 255), 2)
    return frame


def detect_faces_on_frame(frame: np.ndarray) -> tuple[np.ndarray, int]:
    if face_detector is None:
        return frame, 0

    try:
        h, w = frame.shape[:2]
        face_detector.setInputSize((w, h))
        _, faces = face_detector.detect(frame)
        if faces is None:
            return frame, 0

        count = 0
        for face in faces:
            x, y, fw, fh = face[:4].astype(int)
            score = float(face[-1]) if len(face) > 14 else 1.0
            cv2.rectangle(frame, (x, y), (x + fw, y + fh), (40, 235, 120), 2)
            cv2.putText(
                frame,
                f"face {score:.2f}",
                (x, max(20, y - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.66,
                (40, 235, 120),
                2
            )
            count += 1
        return frame, count
    except Exception:
        return frame, 0


def infer_frame(frame: np.ndarray, use_tracking: bool) -> tuple[np.ndarray, dict]:
    # Face detection on raw frame first
    face_canvas = frame.copy()
    face_canvas, face_count = detect_faces_on_frame(face_canvas)

    with infer_lock:
        if use_tracking:
            result = yolo_model.track(
                source=frame,
                persist=True,
                conf=0.38,
                iou=0.45,
                imgsz=960,
                verbose=False,
                tracker="bytetrack.yaml"
            )[0]
        else:
            result = yolo_model.predict(
                source=frame,
                conf=0.38,
                iou=0.45,
                imgsz=960,
                verbose=False
            )[0]

    object_counts = count_objects(result.boxes, result.names)
    annotated = result.plot()

    # Overlay face boxes from face_canvas where face boxes were drawn
    annotated = cv2.addWeighted(annotated, 1.0, face_canvas, 0.0, 0)
    # Since addWeighted above with 0 won't copy, use drawing directly by re-running quickly on annotated
    annotated, face_count = detect_faces_on_frame(annotated)
    annotated = draw_summary(annotated, object_counts, face_count)

    return annotated, {
        "objects": object_counts,
        "faces": face_count,
        "total_objects": int(sum(object_counts.values())),
    }


def process_image(input_path: Path, output_path: Path) -> dict:
    frame = cv2.imread(str(input_path))
    if frame is None:
        raise RuntimeError("Rasmni o‘qib bo‘lmadi")
    rendered, summary = infer_frame(frame, use_tracking=False)
    ok = cv2.imwrite(str(output_path), rendered)
    if not ok:
        raise RuntimeError("Natija rasmni saqlab bo‘lmadi")
    return summary


def process_video_worker(job_id: str, input_path: Path, output_path: Path):
    try:
        update_job(job_id, status="processing", progress=1, message="Video qayta ishlanmoqda...")

        cap = cv2.VideoCapture(str(input_path))
        if not cap.isOpened():
            raise RuntimeError("Video ochilmadi")

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 1 or fps > 120:
            fps = 24.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)

        fourcc = cv2.VideoWriter_fourcc(*"MJPG")
        writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
        if not writer.isOpened():
            cap.release()
            raise RuntimeError("Natija video faylini yaratib bo‘lmadi")

        peak_counts = {}
        peak_faces = 0
        processed = 0

        while True:
            ok, frame = cap.read()
            if not ok:
                break

            rendered, summary = infer_frame(frame, use_tracking=tracking_enabled)
            writer.write(rendered)

            for label, value in summary["objects"].items():
                peak_counts[label] = max(peak_counts.get(label, 0), value)
            peak_faces = max(peak_faces, summary["faces"])
            processed += 1

            if total_frames > 0:
                progress = min(99, int(processed * 100 / total_frames))
            else:
                progress = min(99, processed % 100)

            if processed % 2 == 0 or progress >= 99:
                update_job(
                    job_id,
                    progress=progress,
                    message=f"Video qayta ishlanmoqda... {progress}%"
                )

        cap.release()
        writer.release()

        preview_stream_url = url_for("serve_video_stream", filename=output_path.name)
        download_url = url_for("serve_result", filename=output_path.name)

        update_job(
            job_id,
            status="completed",
            progress=100,
            message="Video tayyor",
            output_file=output_path.name,
            preview_stream_url=preview_stream_url,
            download_url=download_url,
            summary={
                "objects": peak_counts,
                "faces": peak_faces,
                "total_objects": int(sum(peak_counts.values())),
                "frames_processed": processed,
            }
        )
    except Exception as e:
        update_job(job_id, status="error", error=str(e), message=f"Xatolik: {e}")


def open_camera() -> bool:
    global camera
    camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not camera.isOpened():
        camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        camera = None
        return False
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    return True


def stop_camera():
    global camera, camera_running, camera_paused, last_camera_frame
    if camera is not None:
        try:
            camera.release()
        except Exception:
            pass
    camera = None
    camera_running = False
    camera_paused = False
    last_camera_frame = None


def placeholder_frame(text: str) -> np.ndarray:
    canvas = np.full((720, 1280, 3), 236, dtype=np.uint8)
    cv2.putText(canvas, text, (160, 360), cv2.FONT_HERSHEY_SIMPLEX, 1.18, (18, 30, 45), 3)
    return canvas


def mjpeg_bytes_from_frame(frame: np.ndarray):
    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 86])
    if not ok:
        return None
    return b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n"


def live_camera_stream():
    global last_camera_frame

    while True:
        if not camera_running or camera is None:
            frame = placeholder_frame("Kamera hozir o‘chirilgan")
            payload = mjpeg_bytes_from_frame(frame)
            if payload:
                yield payload
            time.sleep(0.15)
            continue

        if camera_paused and last_camera_frame is not None:
            payload = mjpeg_bytes_from_frame(last_camera_frame)
            if payload:
                yield payload
            time.sleep(0.08)
            continue

        ok, raw = camera.read()
        if not ok:
            frame = placeholder_frame("Kameradan frame olinmadi")
            payload = mjpeg_bytes_from_frame(frame)
            if payload:
                yield payload
            time.sleep(0.08)
            continue

        rendered, _ = infer_frame(raw, use_tracking=tracking_enabled)
        last_camera_frame = rendered.copy()
        payload = mjpeg_bytes_from_frame(rendered)
        if payload:
            yield payload


def video_result_stream(file_path: Path):
    if not file_path.exists():
        frame = placeholder_frame("Natija video topilmadi")
        payload = mjpeg_bytes_from_frame(frame)
        if payload:
            yield payload
        return

    cap = cv2.VideoCapture(str(file_path))
    if not cap.isOpened():
        frame = placeholder_frame("Natija videoni ochib bo‘lmadi")
        payload = mjpeg_bytes_from_frame(frame)
        if payload:
            yield payload
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 1 or fps > 120:
        fps = 24.0
    delay = max(0.01, min(0.08, 1.0 / fps))

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        payload = mjpeg_bytes_from_frame(frame)
        if payload:
            yield payload
        time.sleep(delay)

    cap.release()


def maybe_open_browser():
    if os.environ.get("AUTO_OPEN_BROWSER", "1") != "1":
        return
    url = "http://127.0.0.1:5000"
    for _ in range(40):
        try:
            with socket.create_connection(("127.0.0.1", 5000), timeout=1):
                webbrowser.open(url)
                return
        except OSError:
            time.sleep(0.5)


# =========================================================
# ROUTES
# =========================================================
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/model-info")
def api_model_info():
    return jsonify({
        "model_name": model_name,
        "message": model_message,
        "face_model_available": face_detector is not None,
        "face_model_path": str(YUNET_PATH),
        "yolo_local_available": YOLO_LOCAL_PATH.exists(),
        "custom_model_available": YOLO_CUSTOM_PATH.exists(),
    })


@app.route("/api/upload", methods=["POST"])
def api_upload():
    uploaded = request.files.get("file")
    if not uploaded or not uploaded.filename:
        return jsonify({"ok": False, "error": "Fayl topilmadi"}), 400
    if not allowed_file(uploaded.filename):
        return jsonify({"ok": False, "error": "Format qo‘llab-quvvatlanmaydi"}), 400

    saved_name = stamped_name("upload", uploaded.filename)
    saved_path = UPLOAD_DIR / saved_name
    uploaded.save(saved_path)

    upload_id = uuid.uuid4().hex[:12]
    uploaded_items[upload_id] = {
        "id": upload_id,
        "filename": saved_name,
        "path": str(saved_path),
        "type": "image" if is_image(saved_name) else "video",
        "url": url_for("serve_upload", filename=saved_name),
    }

    return jsonify({
        "ok": True,
        "upload_id": upload_id,
        "filename": saved_name,
        "type": uploaded_items[upload_id]["type"],
        "preview_url": uploaded_items[upload_id]["url"],
        "message": "Fayl yuklandi",
    })


@app.route("/api/process", methods=["POST"])
def api_process():
    payload = request.get_json(silent=True) or {}
    upload_id = payload.get("upload_id")
    if not upload_id or upload_id not in uploaded_items:
        return jsonify({"ok": False, "error": "Upload topilmadi. Avval fayl yuklang."}), 400

    item = uploaded_items[upload_id]
    src_path = Path(item["path"])

    if item["type"] == "image":
        output_name = stamped_name("result", f"{src_path.stem}.jpg")
        output_path = RESULT_DIR / output_name
        try:
            summary = process_image(src_path, output_path)
        except Exception as e:
            return jsonify({"ok": False, "error": str(e)}), 500

        return jsonify({
            "ok": True,
            "type": "image",
            "source_file": src_path.name,
            "output_file": output_name,
            "result_url": url_for("serve_result", filename=output_name),
            "download_url": url_for("serve_result", filename=output_name),
            "summary": summary,
        })

    output_name = stamped_name("result", f"{src_path.stem}.avi")
    output_path = RESULT_DIR / output_name
    job_id = create_job_record(src_path.name)

    worker = threading.Thread(
        target=process_video_worker,
        args=(job_id, src_path, output_path),
        daemon=True
    )
    worker.start()

    return jsonify({
        "ok": True,
        "type": "video",
        "job_id": job_id,
        "message": "Video qayta ishlash boshlandi",
    })


@app.route("/api/job/<job_id>")
def api_job(job_id: str):
    if job_id not in jobs:
        return jsonify({"ok": False, "error": "Job topilmadi"}), 404
    return jsonify({"ok": True, **jobs[job_id]})


@app.route("/uploads/<path:filename>")
def serve_upload(filename: str):
    return send_from_directory(UPLOAD_DIR, filename, as_attachment=False)


@app.route("/results/<path:filename>")
def serve_result(filename: str):
    return send_from_directory(RESULT_DIR, filename, as_attachment=False)


@app.route("/video_result_feed/<path:filename>")
def serve_video_stream(filename: str):
    file_path = RESULT_DIR / filename
    return Response(video_result_stream(file_path), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/api/camera/start", methods=["POST"])
def api_camera_start():
    global camera_running, camera_paused
    if camera_running and camera is not None:
        return jsonify({"ok": True, "message": "Kamera allaqachon yoqilgan"})
    if not open_camera():
        return jsonify({"ok": False, "message": "Kamerani ochib bo‘lmadi"}), 500
    camera_running = True
    camera_paused = False
    return jsonify({"ok": True, "message": "Kamera yoqildi"})


@app.route("/api/camera/pause", methods=["POST"])
def api_camera_pause():
    global camera_paused
    if not camera_running:
        return jsonify({"ok": False, "message": "Kamera ishlamayapti"}), 400
    camera_paused = True
    return jsonify({"ok": True, "message": "Pause qilindi"})


@app.route("/api/camera/resume", methods=["POST"])
def api_camera_resume():
    global camera_running, camera_paused
    if camera is None and not open_camera():
        return jsonify({"ok": False, "message": "Kamerani qayta ochib bo‘lmadi"}), 500
    camera_running = True
    camera_paused = False
    return jsonify({"ok": True, "message": "Davom ettirildi"})


@app.route("/api/camera/stop", methods=["POST"])
def api_camera_stop():
    stop_camera()
    return jsonify({"ok": True, "message": "Kamera o‘chirildi"})


@app.route("/api/tracking", methods=["POST"])
def api_tracking():
    global tracking_enabled
    payload = request.get_json(silent=True) or {}
    tracking_enabled = bool(payload.get("enabled", True))
    return jsonify({"ok": True, "tracking_enabled": tracking_enabled})


@app.route("/video_feed")
def video_feed():
    return Response(live_camera_stream(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/api/status")
def api_status():
    return jsonify({
        "camera_running": camera_running,
        "camera_paused": camera_paused,
        "tracking_enabled": tracking_enabled,
        "model_name": model_name,
        "model_message": model_message,
    })


# =========================================================
# STARTUP
# =========================================================
init_models()

if __name__ == "__main__":
    threading.Thread(target=maybe_open_browser, daemon=True).start()
    app.run(host="127.0.0.1", port=5000, debug=False, use_reloader=False)
