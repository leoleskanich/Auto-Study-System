/*
  StudyAI LCD timer for study_gui.py.

  The PC drives everything; this sketch never blocks, so pause, end early,
  breaks and the distraction alarm all show up immediately.

  Serial: 9600 baud, one line every 0.25 s from study_gui.py:
      <alarm>,<distraction_s>,<remaining_s>,<phase>\n     e.g. "0,0,1450,S"
    alarm          1 = sound the buzzer, 0 = quiet
    distraction_s  seconds of the current distraction (0 = not distracted)
    remaining_s    seconds left in the session or break
    phase          S study  P study paused  R ready
                   B break  Q break paused  W break waiting to start
                   D all done
  Same first three fields as A.S.S_arduino.ino / study_display.ino, so those
  sketches still work with the same GUI (they ignore the 4th field).

  Also accepts a bare number of seconds (e.g. type "30" in the Serial
  Monitor, newline on) and counts it down by itself, like the old sketch.

  LCD (16x2):
    line 1  what is going on ("Studying", "Break", "Paused", "PUT PHONE DOWN!")
    line 2  time left, or how long you have been on your phone
  Buzzer: pulsing beep while the alarm is on; a short tune when a study
          session or break ends. LED: solid while distracted, fast blink
          while the alarm is on, slow blink during a break.
  No message for 3 s -> "Waiting for PC", buzzer and LED off (so a crashed
  or unplugged PC can't leave the alarm on).

  Wiring (unchanged from the old sketch):
    LCD RS -> 11, E -> 10, D4 -> 5, D5 -> 4, D6 -> 3, D7 -> 2
    Buzzer (+) -> 6, LED (via 220 ohm) -> 8
*/

#include <LiquidCrystal.h>

const uint8_t PIN_BUZZER = 6;
const uint8_t PIN_LED = 8;
const uint16_t ALARM_HZ = 1000;
const unsigned long WATCHDOG_MS = 3000;

LiquidCrystal lcd(11, 10, 5, 4, 3, 2);  // RS, E, D4, D5, D6, D7

// ---------- State from the PC ----------
int alarmActive = 0;
long distractionTime = 0;
long remainingTime = -1;   // -1 = not sent
char phase = '?';          // '?' = PC didn't send a phase
bool linkAlive = false;
unsigned long lastMessageMs = 0;

// Bare-number countdown (no PC needed)
bool localTimer = false;
unsigned long localEndMs = 0;

char line[32];
uint8_t lineLen = 0;

// ---------- Buzzer ----------
struct Note { uint16_t hz; uint16_t ms; };
const Note TUNE_DONE[] = {{784, 150}, {0, 50}, {988, 150}, {0, 50},
                          {1175, 150}, {0, 50}, {1568, 450}};
const uint8_t TUNE_LEN = sizeof(TUNE_DONE) / sizeof(TUNE_DONE[0]);
int8_t tuneIdx = -1;  // -1 = no tune playing
unsigned long tuneNoteEnd = 0;
bool buzzing = false;

void buzzerOn(uint16_t hz) {
  tone(PIN_BUZZER, hz);
  buzzing = true;
}

void buzzerOff() {
  if (!buzzing) return;
  noTone(PIN_BUZZER);
  buzzing = false;
}

void playTune() {
  tuneIdx = 0;
  tuneNoteEnd = 0;
}

// ---------- LCD (only rewrites a line when its text changes: no flicker) ----------
char shown[2][17];

void setLine(uint8_t row, const char *text) {
  char padded[17];
  snprintf(padded, sizeof(padded), "%-16s", text);
  if (strcmp(padded, shown[row]) == 0) return;
  strcpy(shown[row], padded);
  lcd.setCursor(0, row);
  lcd.print(padded);
}

void formatTime(char *out, size_t size, long seconds) {
  if (seconds < 0) seconds = 0;
  if (seconds >= 3600) {
    snprintf(out, size, "%ld:%02ld:%02ld", seconds / 3600, (seconds / 60) % 60, seconds % 60);
  } else {
    snprintf(out, size, "%02ld:%02ld", seconds / 60, seconds % 60);
  }
}

bool isBreak(char p) { return p == 'B' || p == 'Q' || p == 'W'; }

// ---------- Serial ----------
void handleLine(char *msg) {
  char *comma1 = strchr(msg, ',');

  if (!comma1) {  // bare number: count it down here
    long seconds = atol(msg);
    if (seconds <= 0) return;
    localTimer = true;
    localEndMs = millis() + seconds * 1000UL;
    remainingTime = seconds;
    phase = 'S';
    alarmActive = 0;
    distractionTime = 0;
    return;
  }

  char *comma2 = strchr(comma1 + 1, ',');
  char *comma3 = comma2 ? strchr(comma2 + 1, ',') : NULL;
  long lastRemaining = remainingTime;
  char lastPhase = phase;

  localTimer = false;
  alarmActive = atoi(msg);
  distractionTime = atol(comma1 + 1);
  remainingTime = comma2 ? atol(comma2 + 1) : -1;
  phase = comma3 ? comma3[1] : '?';
  if (phase == '\0') phase = '?';
  lastMessageMs = millis();
  linkAlive = true;

  // A study session or break just ended: play the tune once.
  bool phaseEnded = (lastPhase == 'S' && (isBreak(phase) || phase == 'D')) ||
                    (lastPhase == 'B' && (phase == 'S' || phase == 'D'));
  bool countdownHitZero = phase == '?' && remainingTime == 0 && lastRemaining > 0;
  if (phaseEnded || countdownHitZero) playTune();

  Serial.print(F("Alarm: "));
  Serial.print(alarmActive);
  Serial.print(F(" | Distraction: "));
  Serial.print(distractionTime);
  Serial.print(F(" | Left: "));
  Serial.print(remainingTime);
  Serial.print(F(" | Phase: "));
  Serial.println(phase);
}

void readSerial() {
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\r') continue;
    if (c == '\n') {
      line[lineLen] = '\0';
      if (lineLen) handleLine(line);
      lineLen = 0;
    } else if (lineLen < sizeof(line) - 1) {
      line[lineLen++] = c;
    }
  }
}

// ---------- Outputs ----------
void updateLocalTimer(unsigned long now) {
  if (!localTimer) return;
  long left = (long)(localEndMs - now);
  if (left > 0) {
    remainingTime = (left + 999) / 1000;
  } else {
    localTimer = false;
    remainingTime = 0;
    phase = 'D';
    playTune();
  }
}

void updateOutputs() {
  unsigned long now = millis();
  updateLocalTimer(now);

  if (linkAlive && now - lastMessageMs > WATCHDOG_MS) {
    linkAlive = false;
    alarmActive = 0;
    distractionTime = 0;
    tuneIdx = -1;
    phase = '?';
    remainingTime = -1;
  }
  // After a bare-number countdown, "All done!" stays up until the next input.
  bool active = linkAlive || localTimer;

  // ----- LCD -----
  char timeText[12];
  char text[17];
  formatTime(timeText, sizeof(timeText), remainingTime);

  if (!active && phase != 'D') {
    setLine(0, "StudyAI timer");
    setLine(1, "Waiting for PC..");
  } else if (alarmActive) {
    setLine(0, "PUT PHONE DOWN!");
    formatTime(timeText, sizeof(timeText), distractionTime);
    snprintf(text, sizeof(text), "On phone %s", timeText);
    setLine(1, text);
  } else if (distractionTime > 0) {
    setLine(0, "Phone detected");
    formatTime(timeText, sizeof(timeText), distractionTime);
    snprintf(text, sizeof(text), "On phone %s", timeText);
    setLine(1, text);
  } else {
    const char *title;
    switch (phase) {
      case 'S': title = "Studying"; break;
      case 'P': title = "Paused"; break;
      case 'R': title = "Ready to study"; break;
      case 'B': title = "Break time"; break;
      case 'Q': title = "Break paused"; break;
      case 'W': title = "Break ready"; break;
      case 'D': title = "All done!"; break;
      default:  title = remainingTime == 0 ? "Time's up!" : "Time remaining:";
    }
    setLine(0, title);
    if (phase == 'D') {
      setLine(1, "Great work :)");
    } else {
      snprintf(text, sizeof(text), "Left %s", timeText);
      setLine(1, text);
    }
  }

  // ----- LED -----
  bool ledOn = false;
  if (alarmActive) ledOn = (now / 150) % 2 == 0;
  else if (distractionTime > 0) ledOn = true;
  else if (phase == 'B') ledOn = (now / 1000) % 2 == 0;
  digitalWrite(PIN_LED, ledOn ? HIGH : LOW);

  // ----- Buzzer: the alarm wins over the tune -----
  if (alarmActive) {
    tuneIdx = -1;
    if ((now / 300) % 2 == 0) {
      if (!buzzing) buzzerOn(ALARM_HZ);
    } else {
      buzzerOff();
    }
  } else if (tuneIdx >= 0) {
    if ((long)(now - tuneNoteEnd) >= 0) {
      if (tuneIdx >= TUNE_LEN) {
        tuneIdx = -1;
        buzzerOff();
      } else {
        const Note &n = TUNE_DONE[tuneIdx++];
        if (n.hz) {
          buzzerOn(n.hz);
        } else {
          buzzerOff();
        }
        tuneNoteEnd = now + n.ms;
      }
    }
  } else {
    buzzerOff();
  }
}

void setup() {
  Serial.begin(9600);
  pinMode(PIN_BUZZER, OUTPUT);
  pinMode(PIN_LED, OUTPUT);
  lcd.begin(16, 2);
  lcd.clear();
  shown[0][0] = shown[1][0] = '\0';
  Serial.println(F("StudyAI LCD timer ready"));  // study_gui.py logs this on connect
}

void loop() {
  readSerial();
  updateOutputs();
}
