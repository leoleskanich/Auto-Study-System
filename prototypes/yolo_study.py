"""StudyAI: USB webcam + YOLO object detection on Raspberry Pi 4.

Setup (in a terminal, not in Python):
    sudo apt update
    sudo apt install -y python3-pip python3-venv python3-opencv python3-numpy libgl1 libglib2.0-0 v4l-utils
    mkdir -p ~/StudyAI && cd ~/StudyAI
    python3 -m venv --system-site-packages .venv
    source .venv/bin/activate
    python -m pip install ultralytics

Usage:
    python yolo_study.py

Press Q to quit. This reports observable objects, not proven attention.
"""

import time

import cv2
from ultralytics import YOLO


# ---------- Settings ----------
MODEL_PATH = "yolo26n.pt"  # After NCNN export: "yolo26n_ncnn_model"
CAMERA_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
INFERENCE_SIZE = 320
CONFIDENCE_THRESHOLD = 0.35
DISTRACTION_DELAY_SECONDS = 5

TARGET_OBJECTS = {"person", "cell phone", "book", "laptop", "tv"}


# ---------- Initialize model and camera ----------
model = YOLO(MODEL_PATH)
camera = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_V4L2)
camera.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)

if not camera.isOpened():
    camera.release()
    raise RuntimeError("Cannot open USB webcam. Try CAMERA_INDEX = 1.")


# ---------- Monitor webcam ----------
distraction_start = None
previous_time = time.monotonic()
print("StudyAI running. Press Q to quit.")

try:
    while True:
        success, frame = camera.read()
        if not success:
            print("Failed to read camera frame.")
            break

        results = model.predict(
            source=frame,
            imgsz=INFERENCE_SIZE,
            conf=CONFIDENCE_THRESHOLD,
            device="cpu",
            verbose=False,
        )

        detected_objects = set()

        # Draw boxes for study-related objects.
        for detection in results[0].boxes:
            class_id = int(detection.cls[0])
            label = model.names[class_id]
            confidence = float(detection.conf[0])

            if label not in TARGET_OBJECTS:
                continue

            detected_objects.add(label)
            x1, y1, x2, y2 = map(int, detection.xyxy[0].tolist())
            color = (0, 165, 255) if label == "cell phone" else (0, 255, 0)

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                frame,
                f"{label}: {confidence:.2f}",
                (x1, max(20, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                2,
            )

        # Classify only what we can reasonably observe.
        now = time.monotonic()
        person_visible = "person" in detected_objects
        phone_visible = "cell phone" in detected_objects

        if not person_visible:
            status = "UNCERTAIN"
            distraction_start = None
        elif phone_visible:
            if distraction_start is None:
                distraction_start = now
            status = (
                "POSSIBLE DISTRACTION"
                if now - distraction_start >= DISTRACTION_DELAY_SECONDS
                else "PHONE DETECTED"
            )
        else:
            distraction_start = None
            status = (
                "STUDY SETUP VISIBLE"
                if "book" in detected_objects or "laptop" in detected_objects
                else "UNCERTAIN"
            )

        fps = 1 / max(now - previous_time, 0.001)
        previous_time = now

        cv2.putText(
            frame,
            f"Status: {status}",
            (15, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 255),
            2,
        )
        cv2.putText(
            frame,
            f"FPS: {fps:.1f}",
            (15, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
        )

        cv2.imshow("StudyAI YOLO", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
finally:
    camera.release()
    cv2.destroyAllWindows()
    print("StudyAI stopped.")
