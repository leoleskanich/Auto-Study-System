# Auto Study System (StudyAI)

A study-focus monitor built around a Raspberry Pi 5, a USB webcam and an Arduino. A YOLO object-detection model watches your desk. If a phone overlaps your body for too long, the system counts it as a distraction, sounds a buzzer, flashes an LED, and shows the time on an LCD. A GUI, shown on a small portable 10-inch monitor and controlled with a keyboard and mouse, runs study/break sessions and logs the results.

Course project for IT 254, built by Leo Leskanich, Jonathan Nguyen, Morgan Mills, Josh Kalmes, Nathan Pierce, and Domnick Traverson.

## How it works

```
 USB webcam ──► Raspberry Pi 5 ──USB serial (9600 baud)──► Arduino ──► LCD + buzzer + LED
                 YOLO11n detection
                 + GUI on a 10" monitor
```

1. **Detect.** YOLO11n finds `person`, `cell phone`, `book`, `laptop` and `tablet` in each camera frame, each with its own confidence threshold.
2. **Decide.** A phone box overlapping a person box for 5 s counts as DISTRACTED. After 25 s of continuous distraction the alarm turns on. The alarm can be silenced from the GUI (button or `A` key), which snoozes it for another 25 s.
3. **Report.** Every 0.25 s the Pi sends one line to the Arduino:

   ```
   <alarm>,<distraction_s>,<remaining_s>,<phase>\n      e.g. "0,12,1450,S"
   ```

   `phase` is `S` study, `P` study paused, `R` ready, `B` break, `Q` break paused, `W` break waiting, `D` done. If the Arduino hears nothing for 3 s it silences the buzzer and LED, so a crashed Pi can't leave the alarm on.
4. **Sessions.** The GUI runs study → break → study … for a chosen number of sessions. The break length is the set break time minus that session's distracted time. Results go to `study_sessions.csv`.

Detection is smoothed over the last 3 seconds of frames, so one frame where YOLO misses the phone doesn't reset the distraction timer. Ending a study session early earns no break, and the phone isn't monitored during breaks. The thresholds and timings are constants at the top of `study_gui.py`.

## Repository layout

| Path | What it is |
|---|---|
| `study_gui.py` | Main program: GUI + detection + serial output (Pi 5, also runs on Windows for testing) |
| `Raspberry_Compatible_Code.py` | Command-line detection + alarm loop (no GUI) for the Pi |
| `run_studyai.sh`, `StudyAI.desktop` | Pi launcher and desktop shortcut (edit paths if the project isn't in `/home/pi/StudyAI`) |
| `arduino/Arduino_Timer_Code/` | **Final sketch.** 16x2 LCD + buzzer + LED, reads the 4-field serial line |
| `arduino/study_display/` | Alternative sketch for a 4-digit 7-segment (TM1637) display |
| `arduino/A.S.S_arduino/` | Minimal buzzer-only sketch (first compatible version) |
| `yolo11n.pt`, `yolo11n_ncnn_model/` | YOLO11n weights, plus an NCNN export for faster CPU inference on the Pi |
| `prototypes/yolo_study.py` | First detection prototype (Nov 4): person + phone detection with an on-screen status |
| `prototypes/python_code.py` | Windows test variant of the detection script (COM8, short delays for quick testing) |

## Hardware

- Raspberry Pi 5
- Small portable 10-inch monitor (not a touchscreen) to display the GUI, which keeps the whole system compact and portable. The GUI is laid out for 800x480 and can be resized.
- USB keyboard and mouse to control the GUI
- USB webcam
- Arduino (developed against an Arduino Mega 2560) connected to the Pi over USB
- 16x2 LCD (4-bit mode), buzzer, LED with a 220 Ω resistor

Wiring for `arduino/Arduino_Timer_Code`:

| Part | Arduino pin |
|---|---|
| LCD RS | 11 |
| LCD E | 10 |
| LCD D4 / D5 / D6 / D7 | 5 / 4 / 3 / 2 |
| Buzzer (+) | 6 |
| LED (via 220 Ω) | 8 |

## Setup

### Arduino
Open `arduino/Arduino_Timer_Code/Arduino_Timer_Code.ino` in the Arduino IDE, pick your board and port, and upload. (The LCD uses the built-in `LiquidCrystal` library. The TM1637 sketch needs the "TM1637" library.)

### Raspberry Pi 5
```bash
sudo apt install -y python3-tk python3-serial python3-opencv python3-numpy
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
pip install ultralytics
sudo usermod -aG dialout $USER     # then log out and back in
./run_studyai.sh --fullscreen
```

### Windows (for testing)
```
pip install -r requirements.txt
python study_gui.py
```

### Options
`--minutes 25` `--break 5` `--sessions 4` `--port COM8` (default: auto-detect) `--camera 1` `--model yolo11n.pt` `--no-camera` `--fullscreen`

Keys: `Space` start/pause · `A` silence alarm · `F11` fullscreen · `Esc` leave fullscreen · `Ctrl+Q` quit.

The GUI keeps working as a plain timer if the camera, YOLO model or Arduino is missing.

## Personal contributions

This was a team project. My part:

- Built the working prototype of the whole system, including the **AI detection system** (YOLO person/phone detection and distraction logic).
- Converted the Arduino code so it works with both the Pi 5 GUI and the detection system.
- Debugged the integration between the camera, detection, GUI, serial link and Arduino.
- Worked on the **hardware for displaying the GUI**: provided the small 10-inch monitor that shows the GUI, making the whole system more portable.
- **Tested camera angles** to get reliable detection.

## Notes and limitations

- The project currently needs a **keyboard and mouse** connected to the Pi. The monitor is not a touchscreen. The GUI was designed with large, touch-friendly buttons, so touch input may work with a touchscreen later, but it hasn't been tested.
- The system reports *observable objects* (a phone overlapping a person), not proven attention.
- The standard COCO YOLO model has no `tablet` class, so that entry never triggers. The `book` threshold (0.10) is very low and worth tuning.
- Detection thresholds and smoothing values were tuned on limited test footage. Re-tune them for your own camera angle and lighting.
- YOLO models from Ultralytics are licensed AGPL-3.0. Check the licence terms before reusing or redistributing this project.
