import time
import os
import serial
import cv2
from ultralytics import YOLO


# Settings
MODEL_PATH = "yolo11n.pt"
CAMERA_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
INFERENCE_SIZE = 320

ARDUINO_PORT = "/dev/ttyACM0"
BAUD_RATE = 9600

DISTRACTION_DELAY_SECONDS = 5
ALARM_DELAY_SECONDS = 25
SERIAL_UPDATE_INTERVAL = 0.25

TARGET_OBJECTS = {
    "person": 0.50,
    "cell phone": 0.40,
    "book": 0.10,
    "laptop": 0.55,
    "tablet": 0.35,
}

MODEL_CONFIDENCE = min(TARGET_OBJECTS.values())


def boxes_overlap(box1, box2):
    x1, y1, x2, y2 = box1
    a1, b1, a2, b2 = box2

    return (
        x1 < a2 and
        x2 > a1 and
        y1 < b2 and
        y2 > b1
    )


def format_timer(seconds):
    seconds = int(seconds)

    hours = seconds // 3600
    minutes = (seconds % 3600) // 60
    seconds = seconds % 60

    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


time_requested = float(
    input("How many minutes would you like to study? ")
)

study_duration = time_requested * 60

model = YOLO(MODEL_PATH)


# Initialize hardware
if os.name == "nt":
    camera = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
else:
    camera = cv2.VideoCapture(CAMERA_INDEX)

camera.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)

if not camera.isOpened():
    camera.release()
    raise RuntimeError("Cannot open USB webcam.")

try:
    arduino = serial.Serial(ARDUINO_PORT, BAUD_RATE)
except serial.SerialException:
    camera.release()
    raise

time.sleep(2)


# Initialize timers
session_start = time.monotonic()
previous_time = session_start
last_serial_update = session_start

overlap_start = None
current_distraction = 0
total_distraction = 0
session_elapsed = 0

alarm_active = False
next_alert_at = ALARM_DELAY_SECONDS

print("StudyAI running.")
print("Press A to acknowledge the alarm.")
print("Press Q to quit.")

try:
    arduino.write(b"0,0\n")

    while True:

        success, frame = camera.read()

        if not success:
            print("Failed to read camera frame.")
            break

        results = model.predict(
            source=frame,
            imgsz=INFERENCE_SIZE,
            conf=MODEL_CONFIDENCE,
            device="cpu",
            verbose=False,
        )

        detected_objects = set()
        person_boxes = []
        phone_boxes = []

        # Object detection
        for detection in results[0].boxes:

            class_id = int(detection.cls[0])
            label = model.names[class_id]
            confidence = float(detection.conf[0])

            if label not in TARGET_OBJECTS:
                continue

            if confidence < TARGET_OBJECTS[label]:
                continue

            detected_objects.add(label)

            coordinates = detection.xyxy[0].tolist()
            x1, y1, x2, y2 = map(int, coordinates)

            if label == "person":
                person_boxes.append(coordinates)

            elif label == "cell phone":
                phone_boxes.append(coordinates)

            color = (
                (0, 165, 255)
                if label == "cell phone"
                else (0, 255, 0)
            )

            cv2.rectangle(
                frame, (x1, y1), (x2, y2), color, 2
            )

            cv2.putText(
                frame,
                f"{label}: {confidence:.2f}",
                (x1, max(20, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                2,
            )

        phone_overlap = any(
            boxes_overlap(person, phone)
            for person in person_boxes
            for phone in phone_boxes
        )

        now = time.monotonic()
        session_elapsed = now - session_start

        # Distraction detection
        if phone_overlap:

            if overlap_start is None:
                overlap_start = now

            overlap_elapsed = now - overlap_start

            if overlap_elapsed >= DISTRACTION_DELAY_SECONDS:

                status = "DISTRACTED"
                status_color = (0, 0, 255)

                current_distraction = (
                    overlap_elapsed - DISTRACTION_DELAY_SECONDS
                )

            else:

                status = (
                    f"PHONE OVERLAP: {overlap_elapsed:.1f}/"
                    f"{DISTRACTION_DELAY_SECONDS}s"
                )

                status_color = (0, 165, 255)

        else:

            total_distraction += current_distraction

            current_distraction = 0
            overlap_start = None
            next_alert_at = ALARM_DELAY_SECONDS

            if not person_boxes:

                status = "UNCERTAIN"
                status_color = (0, 255, 255)

            elif (
                "book" in detected_objects
                or "laptop" in detected_objects
            ):

                status = "STUDY SETUP VISIBLE"
                status_color = (0, 255, 0)

            else:

                status = "NO PHONE OVERLAP"
                status_color = (0, 255, 0)

        # Alarm and Arduino communication
        if current_distraction >= next_alert_at:
            alarm_active = True

        if now - last_serial_update >= SERIAL_UPDATE_INTERVAL:

            message = (
                f"{int(alarm_active)},"
                f"{int(current_distraction)}\n"
            )

            arduino.write(message.encode())
            last_serial_update = now

        displayed_total = total_distraction + current_distraction
        remaining_time = max(0, study_duration - session_elapsed)

        fps = 1 / max(now - previous_time, 0.001)
        previous_time = now

        # Webcam display
        display_lines = [
            (
                f"Status: {status}",
                status_color
            ),
            (
                f"Session: {format_timer(session_elapsed)}",
                (255, 255, 255)
            ),
            (
                f"Remaining: {format_timer(remaining_time)}",
                (255, 255, 255)
            ),
            (
                f"Current distraction: {format_timer(current_distraction)}",
                (0, 165, 255)
            ),
            (
                f"Total distracted: {format_timer(displayed_total)}",
                (0, 0, 255)
            ),
            (
                f"Alarm: {'ACTIVE' if alarm_active else 'OFF'}",
                (0, 0, 255) if alarm_active else (0, 255, 0)
            ),
            (
                f"FPS: {fps:.1f}",
                (255, 255, 255)
            ),
        ]

        for index, (message, color) in enumerate(display_lines):

            cv2.putText(
                frame,
                message,
                (15, 30 + index * 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2,
            )

        cv2.imshow("StudyAI YOLO", frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("a") and alarm_active:

            alarm_active = False

            next_alert_at = (
                current_distraction + ALARM_DELAY_SECONDS
            )

            arduino.write(
                f"0,{int(current_distraction)}\n".encode()
            )

            print("Alarm acknowledged.")

        if key == ord("q"):
            break

        if session_elapsed >= study_duration:
            print("Study session complete!")
            break

except KeyboardInterrupt:
    print("\nStudy session interrupted.")

finally:

    camera.release()
    cv2.destroyAllWindows()

    try:
        arduino.write(b"0,0\n")
    except serial.SerialException:
        print("Could not send shutdown command to Arduino.")
    finally:
        arduino.close()

    final_distraction = total_distraction + current_distraction

    distraction_percentage = (
        final_distraction / session_elapsed * 100
        if session_elapsed > 0
        else 0
    )

    print("\n---------- STUDY SESSION RESULTS ----------")
    print(f"Total session time: {format_timer(session_elapsed)}")
    print(f"Total distracted time: {format_timer(final_distraction)}")
    print(f"Distraction percentage: {distraction_percentage:.2f}%")
    print("-------------------------------------------")
    print("StudyAI stopped.")