#!/usr/bin/env python3
"""StudyAI GUI: touch-friendly front end for Raspberry_Compatible_Code.py.

Same detection and alarm rules as Raspberry_Compatible_Code.py:
    * YOLO looks for person / cell phone / book / laptop / tablet, each with
      its own confidence threshold.
    * A phone box overlapping a person box for DISTRACTION_DELAY_SECONDS
      means DISTRACTED; distraction time counts from that point.
    * After ALARM_DELAY_SECONDS of continuous distraction the Arduino alarm
      turns on. "Silence alarm" (or the A key) acknowledges it and snoozes
      it for another ALARM_DELAY_SECONDS.
    * Every 0.25 s the Pi sends
      "<alarm>,<distraction_s>,<remaining_s>,<phase>\\n" at 9600 baud, where
      phase is S study, P paused, R ready, B break, Q break paused,
      W break waiting, D done. Arduino_Timer_Code.ino uses all four fields
      for its 16x2 LCD. The team's A.S.S_arduino.ino reads the first two;
      arduino/study_display/study_display.ino reads the first three.

Break: when a study session finishes, a break starts whose length is the
set break time minus the total distracted time (e.g. 5:00 - 1:20 = 3:40).
Ending a study session early earns no break.
Sessions: set how many study sessions to do in a row. After each break the
next session starts by itself; there's no break after the last session.

What the GUI adds: pick the session length on screen instead of input(),
pause/resume, a results screen, a CSV log, Arduino port picker, and it keeps
working (as a plain timer) if the camera, YOLO, or Arduino is missing.

Windows test:   pip install opencv-python ultralytics pyserial
                python study_gui.py
Raspberry Pi 5: sudo apt install -y python3-tk python3-serial python3-opencv
                (venv with --system-site-packages) pip install ultralytics
                sudo usermod -aG dialout $USER   # then log out/in
                ./run_studyai.sh --fullscreen

Options: --port COM8 | /dev/ttyACM0, --camera 1, --minutes 45, --no-camera.
Keys: Space = start/pause, A = silence alarm, F11 = fullscreen,
Esc = leave fullscreen, Ctrl+Q = quit.
"""

from __future__ import annotations

import argparse
import base64
import csv
import math
import queue
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import tkinter as tk
from tkinter import ttk

try:
    import cv2
except ImportError:  # GUI still works as a plain study timer
    cv2 = None

try:
    import serial
    from serial.tools import list_ports
except ImportError:
    serial = None
    list_ports = None


# ---------- Settings (defaults match Raspberry_Compatible_Code.py) ----------
APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = "yolo11n.pt"
CAMERA_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
INFERENCE_SIZE = 320

BAUD_RATE = 9600
DISTRACTION_DELAY_SECONDS = 5
ALARM_DELAY_SECONDS = 25
SERIAL_UPDATE_INTERVAL = 0.25
# Opening the port resets the board. Data sent while its bootloader runs can
# keep a Mega 2560 stuck in the bootloader, so stay quiet until it has booted
# (or until it says something, which means the sketch is running).
ARDUINO_BOOT_SECONDS = 3.0

# Smoothing so one missed frame doesn't reset the distraction timer
SMOOTH_WINDOW_SECONDS = 3.0   # look at the last 3 s of frames
SMOOTH_ENTER_RATIO = 0.6      # phone use starts when overlap is in >= 60% of them
SMOOTH_RELEASE_SECONDS = 2.0  # and ends after 2 s with no overlap at all

TARGET_OBJECTS = {
    "person": 0.50,
    "cell phone": 0.40,
    "book": 0.10,
    "laptop": 0.55,
    "tablet": 0.35,
}
MODEL_CONFIDENCE = min(TARGET_OBJECTS.values())

LOG_CSV = APP_DIR / "study_sessions.csv"

# ---------- Look ----------
BG = "#1b1f24"
PANEL = "#242a31"
FG = "#e8ecef"
MUTED = "#98a2ad"
ACCENT = "#3d8bfd"
GREEN = "#2e9e5b"
ORANGE = "#d98a1c"
RED = "#c0392b"
GRAY = "#5d6670"
BLUE_GRAY = "#3b5b7a"

if sys.platform.startswith("win"):
    MONO, SANS = "Consolas", "Segoe UI"
elif sys.platform == "darwin":
    MONO, SANS = "Menlo", "Helvetica"
else:
    MONO, SANS = "DejaVu Sans Mono", "DejaVu Sans"


def format_timer(seconds):
    seconds = int(seconds)
    hours = seconds // 3600
    minutes = (seconds % 3600) // 60
    seconds = seconds % 60
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def boxes_overlap(box1, box2):
    x1, y1, x2, y2 = box1
    a1, b1, a2, b2 = box2
    return x1 < a2 and x2 > a1 and y1 < b2 and y2 > b1


def status_color(status):
    if status == "DISTRACTED":
        return RED
    if status.startswith("PHONE OVERLAP"):
        return ORANGE
    if status in ("STUDY SETUP VISIBLE", "NO PHONE OVERLAP"):
        return GREEN
    if status == "UNCERTAIN":
        return GRAY
    return BLUE_GRAY


# ---------- Detection (worker thread) ----------
@dataclass(frozen=True)
class Detection:
    status: str = "STARTING"
    objects: frozenset = frozenset()
    fps: float = 0.0
    overlap_start: float | None = None  # monotonic time phone+person overlap began


class OverlapSmoother:
    """Decides phone use from the last few seconds of frames, not one frame.

    Starts when the phone overlaps the person in at least SMOOTH_ENTER_RATIO
    of the frames in the last SMOOTH_WINDOW_SECONDS. Ends only after no
    overlap has been seen for SMOOTH_RELEASE_SECONDS, so a frame or two where
    YOLO loses the phone doesn't restart the distraction timer.
    """

    def __init__(self, window=None, enter_ratio=None, release=None):
        self.window = SMOOTH_WINDOW_SECONDS if window is None else window
        self.enter_ratio = SMOOTH_ENTER_RATIO if enter_ratio is None else enter_ratio
        self.release = SMOOTH_RELEASE_SECONDS if release is None else release
        self.history = deque()  # (time, overlap) for recent frames
        self.last_overlap = None
        self.start = None       # when the current phone use began

    def update(self, now, overlap):
        self.history.append((now, overlap))
        while now - self.history[0][0] > self.window:
            self.history.popleft()
        if overlap:
            self.last_overlap = now

        if self.start is None:
            hits = [t for t, o in self.history if o]
            if overlap and len(hits) / len(self.history) >= self.enter_ratio:
                self.start = hits[0]  # count from the first overlap in the window
        elif self.last_overlap is None or now - self.last_overlap >= self.release:
            self.start = None
        return self.start


class Detector(threading.Thread):
    """Webcam + YOLO loop from Raspberry_Compatible_Code.py, on its own thread
    so the GUI stays responsive. Keeps only the newest frame and result."""

    def __init__(self, camera_index, model_path, delay_seconds):
        super().__init__(daemon=True)
        self.camera_index = camera_index
        self.model_path = model_path
        self.delay_seconds = delay_seconds  # GUI may change this live
        self.message = ""
        self._lock = threading.Lock()
        self._frame = None
        self._result = Detection()
        self._stop_event = threading.Event()

    def snapshot(self):
        with self._lock:
            return self._frame, self._result, self.message

    def stop(self):
        self._stop_event.set()

    def _publish(self, frame, result, message=None):
        with self._lock:
            self._frame = frame
            self._result = result
            if message is not None:
                self.message = message

    def _open_camera(self):
        if sys.platform.startswith("win"):
            camera = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
        else:
            camera = cv2.VideoCapture(self.camera_index)
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
        camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return camera

    def run(self):
        if cv2 is None:
            self._publish(None, Detection("NO CAMERA"),
                          "OpenCV is not installed.\n"
                          "Windows: pip install opencv-python\n"
                          "Pi: sudo apt install python3-opencv")
            return

        self._publish(None, Detection("STARTING"),
                      "Loading YOLO model...\n(first run downloads it)")
        model, model_error = None, ""
        try:
            from ultralytics import YOLO
            model = YOLO(self.model_path)
        except Exception as exc:  # missing package or model file
            model_error = f"Detection off: {exc}"

        if self._stop_event.is_set():
            return
        self._publish(None, Detection("STARTING"), "Opening camera...")
        camera = self._open_camera()
        if not camera.isOpened():
            camera.release()
            self._publish(None, Detection("NO CAMERA"),
                          f"Cannot open webcam #{self.camera_index}.\n"
                          "Try another Camera # in Settings.")
            return

        smoother = OverlapSmoother()
        previous_time = time.monotonic()
        failures = 0
        try:
            while not self._stop_event.is_set():
                success, frame = camera.read()
                if not success:
                    failures += 1
                    if failures > 20:
                        self._publish(None, Detection("NO CAMERA"),
                                      "Camera stopped sending frames.")
                        return
                    time.sleep(0.1)
                    continue
                failures = 0

                detected = set()
                person_boxes, phone_boxes = [], []
                if model is not None:
                    results = model.predict(source=frame, imgsz=INFERENCE_SIZE,
                                            conf=MODEL_CONFIDENCE, device="cpu",
                                            verbose=False)
                    for box in results[0].boxes:
                        label = model.names[int(box.cls[0])]
                        confidence = float(box.conf[0])
                        if label not in TARGET_OBJECTS or confidence < TARGET_OBJECTS[label]:
                            continue
                        detected.add(label)
                        coordinates = box.xyxy[0].tolist()
                        if label == "person":
                            person_boxes.append(coordinates)
                        elif label == "cell phone":
                            phone_boxes.append(coordinates)
                        x1, y1, x2, y2 = map(int, coordinates)
                        color = (0, 165, 255) if label == "cell phone" else (0, 255, 0)
                        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                        cv2.putText(frame, f"{label}: {confidence:.2f}",
                                    (x1, max(20, y1 - 10)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

                now = time.monotonic()
                phone_overlap = any(boxes_overlap(p, ph)
                                    for p in person_boxes for ph in phone_boxes)
                # Smoothed: survives frames where YOLO briefly loses the phone.
                overlap_start = smoother.update(now, phone_overlap)
                if model is None:
                    status, overlap_start = "NO DETECTION", None
                elif overlap_start is not None:
                    elapsed = now - overlap_start
                    if elapsed >= self.delay_seconds:
                        status = "DISTRACTED"
                    else:
                        status = f"PHONE OVERLAP: {elapsed:.1f}/{self.delay_seconds}s"
                else:
                    if not person_boxes:
                        status = "UNCERTAIN"
                    elif "book" in detected or "laptop" in detected:
                        status = "STUDY SETUP VISIBLE"
                    else:
                        status = "NO PHONE OVERLAP"

                fps = 1 / max(now - previous_time, 0.001)
                previous_time = now
                self._publish(frame, Detection(status, frozenset(detected), fps,
                                               overlap_start), model_error)
        finally:
            camera.release()


# ---------- Arduino serial link ----------
class ArduinoLink:
    """Serial port plus a reader thread that posts incoming lines to a queue."""

    def __init__(self, events: queue.Queue):
        self.events = events
        self.ser = None
        self.port = None
        self.ready_at = 0.0  # monotonic time after which sending is safe
        self._write_lock = threading.Lock()

    @property
    def connected(self):
        return self.ser is not None

    @staticmethod
    def available_ports():
        if list_ports is None:
            return []
        return [(p.device, p.description or "") for p in list_ports.comports()]

    @staticmethod
    def guess_port(ports):
        keys = ("ttyacm", "ttyusb", "arduino", "ch340", "usb serial", "usb-serial", "wchusb")
        for device, description in ports:
            if any(k in f"{device} {description}".lower() for k in keys):
                return device
        return None

    def connect(self, port):
        if serial is None:
            raise RuntimeError("pyserial is not installed")
        self.disconnect()
        ser = serial.Serial(port, BAUD_RATE, timeout=0.2, write_timeout=0.5)
        self.ser, self.port = ser, port
        self.ready_at = time.monotonic() + ARDUINO_BOOT_SECONDS
        threading.Thread(target=self._read_loop, args=(ser,), daemon=True).start()

    def _read_loop(self, ser):
        while self.ser is ser:
            try:
                raw = ser.readline()
            except Exception as exc:  # unplugged, closed, permission lost
                if self.ser is ser:
                    self.events.put(("serial_lost", str(exc)))
                return
            if raw:
                self.ready_at = 0.0  # the sketch is talking, so it has booted
                self.events.put(("rx", raw.decode("ascii", "replace").strip()))

    def send(self, text):
        ser = self.ser
        if ser is None or time.monotonic() < self.ready_at:
            return False
        try:
            with self._write_lock:
                ser.write(text.encode("ascii", "replace"))
            return True
        except Exception as exc:
            self.events.put(("serial_lost", str(exc)))
            return False

    def disconnect(self):
        ser, self.ser, self.port = self.ser, None, None
        if ser is not None:
            try:
                ser.close()
            except Exception:
                pass


# ---------- Touch-friendly number stepper ----------
class Stepper(ttk.Frame):
    """Label  [-] value [+]  with press-and-hold repeat."""

    def __init__(self, parent, text, var, low, high, unit=""):
        super().__init__(parent, style="Panel.TFrame")
        self.var, self.low, self.high = var, low, high
        self._repeat_job = None
        ttk.Label(self, text=text, style="Panel.TLabel").grid(row=0, column=0, sticky="w")
        self.columnconfigure(0, weight=1)
        for col, delta, symbol in ((1, -1, "−"), (3, 1, "+")):
            button = ttk.Button(self, text=symbol, width=3, style="Step.TButton")
            button.grid(row=0, column=col, padx=2)
            button.bind("<ButtonPress-1>", lambda e, d=delta: self._press(d))
            button.bind("<ButtonRelease-1>", lambda e: self._release())
        ttk.Label(self, textvariable=var, width=4, anchor="center",
                  style="Value.TLabel").grid(row=0, column=2)
        ttk.Label(self, text=unit, width=4, style="Muted.TLabel").grid(row=0, column=4)

    def _bump(self, delta):
        self.var.set(min(self.high, max(self.low, self.var.get() + delta)))

    def _press(self, delta):
        self._bump(delta)
        self._repeat_job = self.after(450, self._repeat, delta)

    def _repeat(self, delta):
        self._bump(delta)
        self._repeat_job = self.after(80, self._repeat, delta)

    def _release(self):
        if self._repeat_job:
            self.after_cancel(self._repeat_job)
            self._repeat_job = None


# ---------- Main application ----------
class StudyApp:
    def __init__(self, root: tk.Tk, args):
        self.root = root
        self.args = args
        self.events: queue.Queue = queue.Queue()
        self.link = ArduinoLink(self.events)
        self.detector: Detector | None = None
        self.detection = Detection("CAMERA OFF")

        # Settings
        self.minutes = tk.IntVar(value=args.minutes)
        self.break_minutes = tk.IntVar(value=args.break_minutes)
        self.auto_break = tk.BooleanVar(value=True)
        self.sessions_total = tk.IntVar(value=args.sessions)
        self.round = 1             # which study session of sessions_total we're on
        self.run_studied = 0.0     # totals across all sessions in this run
        self.run_distracted = 0.0
        self.all_done = False
        self._popup = None
        self.delay_s = tk.IntVar(value=DISTRACTION_DELAY_SECONDS)
        self.alarm_delay_s = tk.IntVar(value=ALARM_DELAY_SECONDS)
        self.camera_index = tk.IntVar(value=args.camera)
        self.alarm_stops_on_putdown = tk.BooleanVar(value=False)

        # STUDY: idle -> running <-> paused -> (completed) -> BREAK: running -> done
        # Break length = set break time minus total distracted time.
        self.phase = "STUDY"
        self.state = "idle"
        self.break_length = 0.0
        self.session_started_at = None
        self.elapsed = 0.0
        self.study_time = 0.0
        self.counting_since = 0.0
        self.current_distraction = 0.0
        self.total_distraction = 0.0
        self.distraction_count = 0
        self.alarm_active = False
        self.next_alert_at = float(ALARM_DELAY_SECONDS)
        self.last_tick = time.monotonic()
        self.last_serial_update = 0.0
        self.test_message = None  # (text, until) for the Arduino test buttons
        self.last_rx = ""
        self.connected_at = 0.0
        self.board_replied = True  # only checked after a connect
        self._photo = None
        self._last_frame = None

        self._build_style()
        self._build_layout()
        self._bind_keys()
        self.minutes.trace_add("write", lambda *_: self._minutes_changed())
        self.delay_s.trace_add("write", lambda *_: self._delay_changed())

        if not args.no_camera:
            self.start_camera()
        self.refresh_ports(auto_connect=True)
        self._update_widgets()

        self.root.after(100, self._tick)
        self.root.after(66, self._render_video)
        self.root.after(100, self._poll_events)
        if args.exit_after:
            self.root.after(int(args.exit_after * 1000), self.quit)

    @property
    def planned_s(self):
        if self.phase == "BREAK":
            return self.break_length
        return self.minutes.get() * 60.0

    def break_earned(self):
        """Set break time minus everything distracted so far (never below 0)."""
        if self.phase == "BREAK":
            return self.break_length
        distracted = self.total_distraction + self.current_distraction
        return max(0.0, self.break_minutes.get() * 60.0 - distracted)

    @property
    def remaining(self):
        return max(0.0, self.planned_s - self.elapsed)

    # ----- look & layout -----
    def _build_style(self):
        self.root.configure(bg=BG)
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure(".", background=BG, foreground=FG, font=(SANS, 11))
        style.configure("TFrame", background=BG)
        style.configure("Panel.TFrame", background=PANEL)
        style.configure("TLabel", background=BG, foreground=FG)
        style.configure("Panel.TLabel", background=PANEL, foreground=FG)
        style.configure("Muted.TLabel", background=PANEL, foreground=MUTED, font=(SANS, 10))
        style.configure("Value.TLabel", background=PANEL, foreground=FG, font=(SANS, 13, "bold"))
        style.configure("Timer.TLabel", background=PANEL, foreground=FG, font=(MONO, 40, "bold"))
        style.configure("State.TLabel", background=PANEL, foreground=ACCENT,
                        font=(SANS, 13, "bold"))
        style.configure("TButton", background="#343c46", foreground=FG, borderwidth=0,
                        focusthickness=0, padding=(10, 8), font=(SANS, 12))
        style.map("TButton", background=[("active", "#44505d"), ("disabled", "#2a3038")],
                  foreground=[("disabled", "#5a636d")])
        style.configure("Accent.TButton", background=ACCENT, font=(SANS, 13, "bold"))
        style.map("Accent.TButton", background=[("active", "#5b9dfd")])
        style.configure("Alarm.TButton", background=RED, font=(SANS, 13, "bold"))
        style.map("Alarm.TButton", background=[("active", "#d65445"), ("disabled", "#2a3038")])
        style.configure("Step.TButton", padding=(6, 3), font=(SANS, 13, "bold"))
        style.configure("TCheckbutton", background=PANEL, foreground=FG, font=(SANS, 10))
        style.map("TCheckbutton", background=[("active", PANEL)])
        style.configure("TNotebook", background=BG, borderwidth=0)
        style.configure("TNotebook.Tab", background="#2b323a", foreground=MUTED,
                        padding=(14, 6), font=(SANS, 11, "bold"))
        style.map("TNotebook.Tab", background=[("selected", PANEL)],
                  foreground=[("selected", FG)])
        style.configure("Horizontal.TProgressbar", troughcolor="#15191d", background=ACCENT,
                        bordercolor=PANEL, lightcolor=ACCENT, darkcolor=ACCENT, thickness=8)
        style.configure("Break.Horizontal.TProgressbar", troughcolor="#15191d",
                        background=GREEN, bordercolor=PANEL, lightcolor=GREEN,
                        darkcolor=GREEN, thickness=8)
        style.configure("TCombobox", fieldbackground="#343c46", background="#343c46",
                        foreground=FG, arrowcolor=FG)

    def _build_layout(self):
        self.root.title("StudyAI")
        self.root.geometry("800x480")
        self.root.minsize(640, 400)
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)

        left = ttk.Frame(self.root)
        left.grid(row=0, column=0, sticky="nsew", padx=(8, 4), pady=8)
        left.rowconfigure(0, weight=1)
        left.columnconfigure(0, weight=1)
        self.canvas = tk.Canvas(left, bg="#0f1215", highlightthickness=0)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.canvas_image = self.canvas.create_image(0, 0, anchor="center")
        self.canvas_text = self.canvas.create_text(0, 0, fill=MUTED, font=(SANS, 13),
                                                   justify="center")
        self.status_badge = tk.Label(left, text="CAMERA OFF", fg="white", bg=BLUE_GRAY,
                                     font=(SANS, 14, "bold"), pady=6)
        self.status_badge.grid(row=1, column=0, sticky="ew", pady=(6, 0))
        self.objects_label = ttk.Label(left, text="", foreground=MUTED, font=(SANS, 10))
        self.objects_label.grid(row=2, column=0, sticky="w", pady=(2, 0))

        notebook = ttk.Notebook(self.root, width=300)
        notebook.grid(row=0, column=1, sticky="nsew", padx=(4, 8), pady=8)
        notebook.add(self._build_session_tab(notebook), text="Session")
        notebook.add(self._build_settings_tab(notebook), text="Settings")
        notebook.add(self._build_hardware_tab(notebook), text="Arduino")

    def _build_session_tab(self, parent):
        tab = ttk.Frame(parent, style="Panel.TFrame", padding=10)
        tab.columnconfigure((0, 1), weight=1)

        self.state_label = ttk.Label(tab, text="READY", style="State.TLabel", anchor="center")
        self.state_label.grid(row=0, column=0, columnspan=2, sticky="ew")
        self.timer_label = ttk.Label(tab, text="00:25:00", style="Timer.TLabel",
                                     anchor="center")
        self.timer_label.grid(row=1, column=0, columnspan=2, sticky="ew")
        self.progress = ttk.Progressbar(tab, mode="determinate", maximum=1000)
        self.progress.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(0, 6))

        Stepper(tab, "Study time", self.minutes, 1, 240, "min").grid(
            row=3, column=0, columnspan=2, sticky="ew", pady=(0, 6))

        self.start_button = ttk.Button(tab, text="Start", style="Accent.TButton",
                                       command=self.toggle_start)
        self.start_button.grid(row=4, column=0, sticky="ew", padx=(0, 2), pady=2)
        self.end_button = ttk.Button(tab, text="End", command=self.end_session)
        self.end_button.grid(row=4, column=1, sticky="ew", padx=(2, 0), pady=2)
        self.alarm_button = ttk.Button(tab, text="Silence alarm (A)", style="Alarm.TButton",
                                       command=self.acknowledge_alarm)
        self.alarm_button.grid(row=5, column=0, columnspan=2, sticky="ew", pady=2)

        stats = ttk.Frame(tab, style="Panel.TFrame")
        stats.grid(row=6, column=0, columnspan=2, sticky="ew", pady=(8, 0))
        stats.columnconfigure(1, weight=1)
        self.stat_vars = {}
        for row, key in enumerate(("Session", "Current distraction", "Total distracted",
                                   "Distraction %", "Alarm", "Break earned")):
            ttk.Label(stats, text=key, style="Muted.TLabel").grid(row=row, column=0, sticky="w")
            var = tk.StringVar(value="-")
            ttk.Label(stats, textvariable=var, style="Panel.TLabel").grid(
                row=row, column=1, sticky="e")
            self.stat_vars[key] = var
        return tab

    def _build_settings_tab(self, parent):
        tab = ttk.Frame(parent, style="Panel.TFrame", padding=10)
        tab.columnconfigure(0, weight=1)
        Stepper(tab, "Sessions", self.sessions_total, 1, 12).grid(row=0, sticky="ew", pady=2)
        Stepper(tab, "Break", self.break_minutes, 0, 60, "min").grid(row=1, sticky="ew", pady=2)
        ttk.Checkbutton(tab, text="Start break automatically",
                        variable=self.auto_break).grid(row=2, sticky="w", pady=2)
        Stepper(tab, "Phone grace", self.delay_s, 1, 60, "sec").grid(row=3, sticky="ew", pady=2)
        Stepper(tab, "Alarm after", self.alarm_delay_s, 1, 300, "sec").grid(
            row=4, sticky="ew", pady=2)
        ttk.Checkbutton(tab, text="Alarm stops when phone is put down",
                        variable=self.alarm_stops_on_putdown).grid(row=5, sticky="w", pady=2)

        ttk.Separator(tab).grid(row=6, sticky="ew", pady=5)
        Stepper(tab, "Camera #", self.camera_index, 0, 9).grid(row=7, sticky="ew", pady=2)
        self.camera_button = ttk.Button(tab, command=self.toggle_camera)
        self.camera_button.grid(row=8, sticky="ew", pady=3)
        self._update_camera_button()

        ttk.Separator(tab).grid(row=9, sticky="ew", pady=5)
        buttons = ttk.Frame(tab, style="Panel.TFrame")
        buttons.grid(row=10, sticky="ew")
        buttons.columnconfigure((0, 1), weight=1)
        ttk.Button(buttons, text="Fullscreen", command=self.toggle_fullscreen).grid(
            row=0, column=0, sticky="ew", padx=(0, 2))
        ttk.Button(buttons, text="Quit", command=self.quit).grid(
            row=0, column=1, sticky="ew", padx=(2, 0))
        return tab

    def _build_hardware_tab(self, parent):
        tab = ttk.Frame(parent, style="Panel.TFrame", padding=10)
        tab.columnconfigure((0, 1), weight=1)
        tab.rowconfigure(5, weight=1)

        self.port_var = tk.StringVar()
        self.port_box = ttk.Combobox(tab, textvariable=self.port_var, state="readonly",
                                     font=(SANS, 11))
        self.port_box.grid(row=0, column=0, columnspan=2, sticky="ew", pady=2)
        ttk.Button(tab, text="Refresh", command=self.refresh_ports).grid(
            row=1, column=0, sticky="ew", padx=(0, 2), pady=2)
        self.connect_button = ttk.Button(tab, text="Connect", style="Accent.TButton",
                                         command=self.toggle_connection)
        self.connect_button.grid(row=1, column=1, sticky="ew", padx=(2, 0), pady=2)
        self.link_label = ttk.Label(tab, text="Not connected", style="Muted.TLabel")
        self.link_label.grid(row=2, column=0, columnspan=2, sticky="w", pady=(2, 6))

        ttk.Button(tab, text="Test alarm",
                   command=lambda: self._test("1,30,{r},{p}\n")).grid(
            row=3, column=0, sticky="ew", padx=(0, 2), pady=2)
        ttk.Button(tab, text="Test display",
                   command=lambda: self._test("0,42,{r},{p}\n")).grid(
            row=3, column=1, sticky="ew", padx=(2, 0), pady=2)
        ttk.Label(tab, text=f"Sends \"alarm,distraction_s,remaining_s,phase\" "
                            f"at {BAUD_RATE} baud",
                  style="Muted.TLabel", wraplength=280).grid(
            row=4, column=0, columnspan=2, sticky="w")

        self.log_text = tk.Text(tab, height=6, bg="#15191d", fg=MUTED, relief="flat",
                                font=(MONO, 9), wrap="word", state="disabled")
        self.log_text.grid(row=5, column=0, columnspan=2, sticky="nsew", pady=(6, 0))
        return tab

    def _bind_keys(self):
        self.root.bind("<space>", lambda e: self.toggle_start())
        self.root.bind("<KeyPress-a>", lambda e: self.acknowledge_alarm())
        self.root.bind("<F11>", lambda e: self.toggle_fullscreen())
        self.root.bind("<Escape>", lambda e: self.root.attributes("-fullscreen", False))
        self.root.bind("<Control-q>", lambda e: self.quit())
        self.root.protocol("WM_DELETE_WINDOW", self.quit)
        if self.args.fullscreen:
            self.root.attributes("-fullscreen", True)

    def log(self, message):
        stamp = datetime.now().strftime("%H:%M:%S")
        self.log_text.configure(state="normal")
        self.log_text.insert("end", f"{stamp} {message}\n")
        if int(self.log_text.index("end-1c").split(".")[0]) > 200:
            self.log_text.delete("1.0", "50.0")
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    # ----- camera -----
    def start_camera(self):
        self.stop_camera()
        self.detector = Detector(self.camera_index.get(), self.args.model, self.delay_s.get())
        self.detector.start()
        self._update_camera_button()

    def stop_camera(self):
        if self.detector is not None:
            self.detector.stop()
            self.detector = None
        self.detection = Detection("CAMERA OFF")
        self._last_frame = None
        self._update_camera_button()

    def toggle_camera(self):
        if self.detector is not None:
            self.stop_camera()
        else:
            self.start_camera()

    def _update_camera_button(self):
        if hasattr(self, "camera_button"):
            self.camera_button.configure(
                text="Stop camera" if self.detector else "Start camera")

    def _delay_changed(self):
        if self.detector is not None:
            self.detector.delay_seconds = self.delay_s.get()

    def _render_video(self):
        self.root.after(66, self._render_video)
        width = max(self.canvas.winfo_width(), 1)
        height = max(self.canvas.winfo_height(), 1)
        self.canvas.coords(self.canvas_image, width // 2, height // 2)

        frame, message = None, "Camera off\n(Settings → Start camera)"
        if self.detector is not None:
            frame, self.detection, message = self.detector.snapshot()
            message = message or "Starting camera..."

        if frame is None:
            self.canvas.itemconfigure(self.canvas_image, image="")
            self.canvas.itemconfigure(self.canvas_text, text=message)
            self.canvas.coords(self.canvas_text, width // 2, height // 2)
            self._photo = None
        elif frame is not self._last_frame:
            self._last_frame = frame
            scale = min(width / frame.shape[1], height / frame.shape[0])
            size = (max(1, int(frame.shape[1] * scale)), max(1, int(frame.shape[0] * scale)))
            small = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
            ok, png = cv2.imencode(".png", small, [cv2.IMWRITE_PNG_COMPRESSION, 1])
            if ok:
                self._photo = tk.PhotoImage(data=base64.b64encode(png.tobytes()).decode())
                self.canvas.itemconfigure(self.canvas_image, image=self._photo)
            # Only keep text on top of the video for "Detection off" warnings.
            warn = message if message.startswith("Detection off") else ""
            self.canvas.itemconfigure(self.canvas_text, text=warn)
            self.canvas.coords(self.canvas_text, width // 2, 20)

        status = self.detection.status
        self.status_badge.configure(text=status, bg=status_color(status))
        if frame is not None:
            objects = ", ".join(sorted(self.detection.objects)) or "nothing"
            self.objects_label.configure(
                text=f"Seen: {objects}   |   {self.detection.fps:.1f} FPS")
        else:
            self.objects_label.configure(text="")

    # ----- session -----
    def _minutes_changed(self):
        if self.state == "done":
            self.phase, self.state = "STUDY", "idle"
        self._update_widgets()

    def _reset_session(self):
        self.phase = "STUDY"
        self.session_started_at = datetime.now()
        self.elapsed = 0.0
        self.study_time = 0.0
        self.current_distraction = 0.0
        self.total_distraction = 0.0
        self.distraction_count = 0
        self.alarm_active = False
        self.next_alert_at = float(self.alarm_delay_s.get())
        self.break_length = 0.0

    def toggle_start(self):
        if self.state == "running":
            if self.phase == "STUDY":
                self._end_distraction()
            self.state = "paused"
            self.log("Paused")
        else:
            if self.state == "done" or (self.state == "idle" and self.phase == "STUDY"):
                self.round = 1
                self.run_studied = self.run_distracted = 0.0
                self.all_done = False
                self._reset_session()
                self.log(f"Session 1/{self.sessions_total.get()} started "
                         f"({self.minutes.get()} min)")
            elif self.state == "idle":  # break waiting to start
                self.log(f"Break started ({format_timer(self.break_length)})")
            else:
                self.log("Resumed")
            self.state = "running"
            self.last_tick = self.counting_since = time.monotonic()
        self._send_serial(force=True)
        self._update_widgets()

    def end_session(self):
        """End button: stops the whole run (no break earned), or skips the break
        and goes straight to the next session."""
        if self.phase == "STUDY" and self.state in ("running", "paused"):
            self._finish_study(completed=False)
        elif self.phase == "BREAK" and self.state != "done":
            self._finish_break(skipped=True)

    def acknowledge_alarm(self):
        if not self.alarm_active:
            return
        self.alarm_active = False
        self.next_alert_at = self.current_distraction + self.alarm_delay_s.get()
        self.log("Alarm acknowledged")
        self._send_serial(force=True)
        self._update_widgets()

    def _end_distraction(self):
        """Phone put down (or session paused): bank the distraction time."""
        if self.current_distraction > 0:
            self.log(f"Distraction ended ({format_timer(self.current_distraction)})")
        self.total_distraction += self.current_distraction
        self.current_distraction = 0.0
        self.next_alert_at = float(self.alarm_delay_s.get())
        if self.alarm_active and (self.alarm_stops_on_putdown.get() or self.state != "running"):
            self.alarm_active = False

    def _update_distraction(self, now):
        start = self.detection.overlap_start
        if start is not None:
            start = max(start, self.counting_since)  # don't count time before Start
        if start is not None and now - start >= self.delay_s.get():
            if self.current_distraction == 0:
                self.distraction_count += 1
                self.log("Distracted (phone overlaps person)")
            self.current_distraction = now - start - self.delay_s.get()
            if self.current_distraction >= self.next_alert_at and not self.alarm_active:
                self.alarm_active = True
                self.log("ALARM on")
        elif self.current_distraction > 0:
            self._end_distraction()

    def _finish_study(self, completed):
        self._end_distraction()
        self.alarm_active = False
        self.study_time = self.elapsed
        self.run_studied += self.elapsed
        self.run_distracted += self.total_distraction
        last = self.round >= self.sessions_total.get()
        more_sessions = completed and not last
        set_break = self.break_minutes.get() * 60.0
        # Breaks only happen between sessions, not after the last one.
        self.break_length = self.break_earned() if more_sessions else 0.0
        self._write_log_row(completed)
        self.log(f"Session {self.round}/{self.sessions_total.get()} "
                 f"{'complete' if completed else 'ended early'}; "
                 f"break earned {format_timer(self.break_length)}")
        self.all_done = completed and last
        rows = self._result_rows(completed, set_break, last)

        if self.break_length > 0:
            self.phase = "BREAK"
            self.elapsed = 0.0
            self.state = "running" if self.auto_break.get() else "idle"
            self.last_tick = self.counting_since = time.monotonic()
            if self.state == "running":
                self.log(f"Break started ({format_timer(self.break_length)})")
        elif more_sessions:
            self._start_next_session()  # no break earned: straight to the next one
        else:
            self.state = "done"
        self._send_serial(force=True)
        self._update_widgets()
        self._show_results(completed, rows)

    def _finish_break(self, skipped=False):
        self.log("Break skipped" if skipped else "Break over - time to study!")
        if self.round < self.sessions_total.get():
            self._start_next_session()
        else:
            self.elapsed = self.planned_s
            self.state = "done"
        self._send_serial(force=True)
        self._update_widgets()

    def _start_next_session(self):
        # A single "remaining = 0" message makes the Arduino play its chime.
        self.link.send("0,0,0\n")
        self.round += 1
        self._reset_session()
        self.state = "running"
        self.last_tick = self.counting_since = time.monotonic()
        self.log(f"Session {self.round}/{self.sessions_total.get()} started "
                 f"({self.minutes.get()} min)")

    def _tick(self):
        self.root.after(100, self._tick)
        now = time.monotonic()
        dt, self.last_tick = now - self.last_tick, now
        if self.state == "running":
            self.elapsed += dt
            if self.phase == "STUDY":
                self._update_distraction(now)
            if self.elapsed >= self.planned_s:
                self.elapsed = self.planned_s
                if self.phase == "STUDY":
                    self._finish_study(completed=True)
                else:
                    self._finish_break()
                return
        self._send_serial()
        self._update_widgets()

    def _studied(self):
        """Study seconds so far (frozen once the break starts)."""
        return self.study_time if self.phase == "BREAK" else self.elapsed

    def _distraction_pct(self):
        total = self.total_distraction + self.current_distraction
        studied = self._studied()
        return total / studied * 100 if studied > 0 else 0.0

    def _update_widgets(self):
        on_break = self.phase == "BREAK"
        shown = 0 if self.state == "done" else math.ceil(self.remaining)
        self.timer_label.configure(text=format_timer(shown),
                                   foreground=GREEN if on_break else FG)
        planned = self.planned_s
        self.progress.configure(style="Break.Horizontal.TProgressbar" if on_break
                                else "Horizontal.TProgressbar")
        self.progress["value"] = (1000 * self.elapsed / planned
                                  if planned and self.state != "idle" else 0)

        if on_break:
            state_text = {"idle": "BREAK READY", "running": "BREAK", "paused": "BREAK PAUSED",
                          "done": "BREAK OVER"}[self.state]
            state_color = GREEN
        else:
            state_text = {"idle": "READY", "running": "STUDYING", "paused": "PAUSED",
                          "done": "SESSION ENDED"}[self.state]
            state_color = ACCENT
        if self.state == "done" and self.all_done:
            state_text, state_color = "ALL SESSIONS DONE", GREEN
        total = self.sessions_total.get()
        if self.state != "done" and total > 1:
            shown_round = self.round if self.state != "idle" or on_break else 1
            state_text += f"  ·  {min(shown_round, total)}/{total}"
        if self.alarm_active:
            state_text, state_color = "ALARM!", RED
        elif self.current_distraction > 0:
            state_text, state_color = "DISTRACTED", ORANGE
        self.state_label.configure(text=state_text, foreground=state_color)

        start_text = {"idle": "Start break" if on_break else "Start", "running": "Pause",
                      "paused": "Resume", "done": "New session"}[self.state]
        self.start_button.configure(text=start_text)
        self.end_button.configure(text="Skip break" if on_break else "End")
        can_end = (self.state in ("running", "paused")
                   or (on_break and self.state == "idle"))
        self.end_button.state(["!disabled"] if can_end else ["disabled"])
        self.alarm_button.state(["!disabled"] if self.alarm_active else ["disabled"])

        self.stat_vars["Session"].set(format_timer(self._studied()))
        self.stat_vars["Current distraction"].set(format_timer(self.current_distraction))
        self.stat_vars["Total distracted"].set(
            format_timer(self.total_distraction + self.current_distraction))
        self.stat_vars["Distraction %"].set(f"{self._distraction_pct():.1f}%")
        self.stat_vars["Alarm"].set("ACTIVE" if self.alarm_active else "OFF")
        self.stat_vars["Break earned"].set(format_timer(math.ceil(self.break_earned())))

    def _result_rows(self, completed, set_break, last):
        total = self.sessions_total.get()
        rows = [("Session", f"{self.round} of {total}"),
                ("Total session time", format_timer(self.study_time)),
                ("Total distracted time", format_timer(self.total_distraction)),
                ("Distraction percentage", f"{self._distraction_pct():.2f}%"),
                ("Times distracted", str(self.distraction_count))]
        if not completed:
            rows.append(("Break", "none (ended early)"))
        elif last:
            rows.append(("Break", "none (last session)"))
        else:
            rows.append(("Break", f"{format_timer(set_break)} − "
                                  f"{format_timer(self.total_distraction)} = "
                                  f"{format_timer(self.break_length)}"))
        if (last or not completed) and self.round > 1:
            pct = self.run_distracted / self.run_studied * 100 if self.run_studied else 0
            rows += [("All sessions: studied", format_timer(self.run_studied)),
                     ("All sessions: distracted",
                      f"{format_timer(self.run_distracted)} ({pct:.1f}%)")]
        return rows

    def _show_results(self, completed, rows):
        if self._popup is not None and self._popup.winfo_exists():
            self._popup.destroy()  # don't stack popups if nobody pressed OK
        popup = self._popup = tk.Toplevel(self.root, bg=PANEL, padx=24, pady=18)
        popup.title("Study session results")
        popup.transient(self.root)
        popup.resizable(False, False)
        if self.all_done:
            title = "All sessions complete!"
        else:
            title = "Session complete!" if completed else "Session ended"
        tk.Label(popup, text=title, bg=PANEL, fg=GREEN if completed else ORANGE,
                 font=(SANS, 18, "bold")).pack(pady=(0, 10))
        for label, value in rows:
            line = tk.Frame(popup, bg=PANEL)
            line.pack(fill="x", pady=2)
            tk.Label(line, text=label, bg=PANEL, fg=MUTED, font=(SANS, 12)).pack(side="left")
            tk.Label(line, text=value, bg=PANEL, fg=FG,
                     font=(SANS, 12, "bold")).pack(side="right", padx=(24, 0))
        if completed and self.break_length <= 0 and not self.all_done:
            tk.Label(popup, text="No break earned: distracted time used it all up.",
                     bg=PANEL, fg=ORANGE, font=(SANS, 11)).pack(pady=(8, 0))
        ttk.Button(popup, text="OK", style="Accent.TButton",
                   command=popup.destroy).pack(fill="x", pady=(14, 0))
        popup.update_idletasks()
        x = self.root.winfo_rootx() + (self.root.winfo_width() - popup.winfo_width()) // 2
        y = self.root.winfo_rooty() + (self.root.winfo_height() - popup.winfo_height()) // 2
        popup.geometry(f"+{max(x, 0)}+{max(y, 0)}")
        popup.bind("<Return>", lambda e: popup.destroy())
        popup.focus_set()

    # ----- Arduino -----
    def _serial_message(self):
        if self.test_message and time.monotonic() < self.test_message[1]:
            return self.test_message[0].format(r=int(self.remaining), p=self._phase_code())
        self.test_message = None
        if self.state == "done":
            remaining = 0
        else:
            remaining = math.ceil(self.remaining)  # show 25:00, not 24:59, at start
        return (f"{int(self.alarm_active)},{int(self.current_distraction)},"
                f"{remaining},{self._phase_code()}\n")

    def _phase_code(self):
        """One letter for the Arduino LCD (Arduino_Timer_Code.ino)."""
        if self.state == "done":
            return "D"
        if self.phase == "BREAK":
            return {"idle": "W", "running": "B", "paused": "Q"}[self.state]
        return {"idle": "R", "running": "S", "paused": "P"}[self.state]

    def _send_serial(self, force=False):
        now = time.monotonic()
        if self.link.connected and (force or now - self.last_serial_update >= SERIAL_UPDATE_INTERVAL):
            self.link.send(self._serial_message())
            self.last_serial_update = now

    def _test(self, template):
        if not self.link.connected:
            self.log("Not connected")
            return
        self.test_message = (template, time.monotonic() + 2.0)
        text = template.format(r=int(self.remaining), p=self._phase_code())
        self.log(f"Test: {text.strip()} (2 s)")
        self._send_serial(force=True)

    def refresh_ports(self, auto_connect=False):
        if serial is None:
            self.port_box.configure(values=[])
            self.link_label.configure(text="pyserial not installed")
            self.connect_button.state(["disabled"])
            self.log("pyserial missing (pip install pyserial / apt install python3-serial)")
            return
        ports = ArduinoLink.available_ports()
        self.port_box.configure(values=[device for device, _ in ports])
        preferred = self.args.port or ArduinoLink.guess_port(ports)
        if preferred:
            self.port_var.set(preferred)
        elif ports and not self.port_var.get():
            self.port_var.set(ports[0][0])
        self.log("Ports: " + (", ".join(f"{d} ({desc})" for d, desc in ports) or "none found"))
        if auto_connect and preferred and not self.link.connected:
            self.connect(preferred)

    def toggle_connection(self):
        if self.link.connected:
            self.disconnect()
        elif self.port_var.get():
            self.connect(self.port_var.get())
        else:
            self.log("Pick a port first")

    def connect(self, port):
        try:
            self.link.connect(port)
        except Exception as exc:
            self.log(f"Connect failed: {exc}")
            if "denied" in str(exc).lower() or "busy" in str(exc).lower():
                self.log("Is the Arduino IDE Serial Monitor open? Close it.")
            return
        self.connect_button.configure(text="Disconnect")
        self.link_label.configure(text=f"Connected to {port}")
        self.log(f"Connected to {port} at {BAUD_RATE} baud")
        self.connected_at = time.monotonic()
        self.board_replied = False

    def disconnect(self):
        if self.link.connected:
            self.link.send("0,0,0\n")
        self.link.disconnect()
        self.connect_button.configure(text="Connect")
        self.link_label.configure(text="Not connected")
        self.log("Disconnected")

    def _poll_events(self):
        self.root.after(100, self._poll_events)
        while True:
            try:
                kind, payload = self.events.get_nowait()
            except queue.Empty:
                break
            if kind == "rx":
                self.board_replied = True
                if payload and payload != self.last_rx:  # Arduino echoes 4x/sec
                    self.last_rx = payload
                    self.log(f"Arduino: {payload}")
            elif kind == "serial_lost":
                self.log(f"Serial lost: {payload}")
                self.link.disconnect()
                self.connect_button.configure(text="Connect")
                self.link_label.configure(text="Connection lost")
        # Every supported sketch echoes what it receives, so silence means the
        # wrong sketch (or none) is on the board, or it's the wrong port.
        if (self.link.connected and not self.board_replied
                and time.monotonic() - self.connected_at > 5):
            self.board_replied = True  # warn once per connection
            self.log(f"No reply from the board on {self.link.port}. Is "
                     "Arduino_Timer_Code.ino uploaded, and is this the right port?")
            self.link_label.configure(text=f"Connected to {self.link.port} (no reply)")

    # ----- misc -----
    def _write_log_row(self, completed):
        started = self.session_started_at or datetime.now()
        row = {
            "date": started.strftime("%Y-%m-%d"),
            "start": started.strftime("%H:%M:%S"),
            "planned_min": self.minutes.get(),
            "session_time": format_timer(self.elapsed),
            "distracted_time": format_timer(self.total_distraction),
            "distraction_pct": f"{self._distraction_pct():.2f}",
            "times_distracted": self.distraction_count,
            "completed": "yes" if completed else "no",
            "session": f"{self.round}/{self.sessions_total.get()}",
            "break_set": format_timer(self.break_minutes.get() * 60),
            "break_earned": format_timer(self.break_length),
        }
        try:
            existing = []
            if LOG_CSV.exists():
                with LOG_CSV.open(newline="") as handle:
                    reader = csv.DictReader(handle)
                    if reader.fieldnames != list(row):  # older file: upgrade columns
                        existing = list(reader)
            if existing:
                with LOG_CSV.open("w", newline="") as handle:
                    writer = csv.DictWriter(handle, fieldnames=list(row), restval="")
                    writer.writeheader()
                    writer.writerows({k: r.get(k, "") for k in row} for r in existing)
            new_file = not LOG_CSV.exists()
            with LOG_CSV.open("a", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(row))
                if new_file:
                    writer.writeheader()
                writer.writerow(row)
        except OSError as exc:
            self.log(f"Could not write log: {exc}")

    def toggle_fullscreen(self):
        self.root.attributes("-fullscreen", not self.root.attributes("-fullscreen"))

    def quit(self):
        if (self.phase == "STUDY" and self.state in ("running", "paused")
                and self.elapsed >= 60):
            self._end_distraction()
            self._write_log_row(completed=False)
        self.stop_camera()
        if self.link.connected:
            self.disconnect()
        self.root.destroy()


def parse_args():
    parser = argparse.ArgumentParser(description="StudyAI GUI")
    parser.add_argument("--port", help="Arduino serial port, e.g. COM8 or /dev/ttyACM0 "
                                       "(default: auto-detect)")
    parser.add_argument("--camera", type=int, default=CAMERA_INDEX, help="webcam index")
    parser.add_argument("--model", default=MODEL_PATH, help="YOLO model path")
    parser.add_argument("--minutes", type=int, default=25, help="study session length")
    parser.add_argument("--sessions", type=int, default=4,
                        help="study sessions in a row (next one starts after the break)")
    parser.add_argument("--break", dest="break_minutes", type=int, default=5,
                        help="break length before distracted time is subtracted")
    parser.add_argument("--no-camera", action="store_true", help="start with camera off")
    parser.add_argument("--fullscreen", action="store_true", help="start fullscreen")
    parser.add_argument("--exit-after", type=float, help=argparse.SUPPRESS)  # smoke tests
    return parser.parse_args()


def main():
    args = parse_args()
    root = tk.Tk()
    StudyApp(root, args)
    root.mainloop()


if __name__ == "__main__":
    main()
