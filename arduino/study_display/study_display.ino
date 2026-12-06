/*
  StudyAI Arduino: extends the team's A.S.S_arduino.ino (buzzer on pin 8) with
  a 4-digit 7-segment display and an LED. Same serial format, same baud rate,
  so it works with both study_gui.py and Raspberry_Compatible_Code.py.

  Serial: 9600 baud, one line every 0.25 s from the Pi:
      <alarm>,<distraction_s>[,<remaining_s>]\n        e.g. "0,12,1450"
    alarm          1 = sound the buzzer, 0 = quiet       (team's field)
    distraction_s  seconds of current distraction        (team's field)
    remaining_s    seconds left in the session            (study_gui.py only)

  Display:
    distracted (distraction_s > 0) -> "d" + seconds, e.g. "d 37"
    otherwise                      -> remaining time, MM:SS (HH:MM over 1 hour)
    remaining hits 0               -> "donE" + a short tune
    no messages for 3 s            -> "----", buzzer and LED off (so a crashed
                                       Pi can't leave the alarm screaming)
  LED: off normally, solid while distracted, fast blink while alarm is on.
  It still echoes "Alarm: x | Distraction: y" like the team's sketch.

  Wiring (default, TM1637 4-digit module):
    TM1637 CLK -> D2, DIO -> D3, VCC -> 5V, GND -> GND
    Buzzer (+) -> D8 (passive piezo; set BUZZER_ACTIVE 1 for an active buzzer)
    LED anode  -> 220 ohm -> A1, cathode -> GND
  Library: "TM1637" by Avishay Orpaz (Library Manager).

  Bare 12-pin 4-digit display instead of a TM1637 module? Set USE_TM1637 0 and
  wire segments A,B,C,D,E,F,G,DP -> D2,D3,D4,D5,D6,D7,D9,D10 (220 ohm each) and
  digit commons 1..4 -> D11,D12,D13,A2. Set COMMON_ANODE to match your part.
*/

#define USE_TM1637     1
#define BUZZER_ACTIVE  0   // 0 = passive piezo (tone), 1 = active buzzer
#define COMMON_ANODE   0   // bare displays only
#define ALARM_PULSE    1   // 1 = beep-beep-beep, 0 = continuous tone like the team's sketch

const uint8_t PIN_BUZZER = 8;
const uint8_t PIN_LED    = A1;
const uint16_t ALARM_HZ  = 1000;
const unsigned long WATCHDOG_MS = 3000;

#if USE_TM1637
  #include <TM1637Display.h>
  TM1637Display tm(2, 3);  // CLK, DIO
#else
  const uint8_t SEG_PINS[8]   = {2, 3, 4, 5, 6, 7, 9, 10};  // A B C D E F G DP
  const uint8_t DIGIT_PINS[4] = {11, 12, 13, A2};
  uint8_t muxDigit = 0;
  unsigned long muxLast = 0;
#endif

// ---------- Display ----------
const uint8_t DIGITS[10] = {0x3F, 0x06, 0x5B, 0x4F, 0x66, 0x6D, 0x7D, 0x07, 0x7F, 0x6F};
const uint8_t SEG_d = 0x5E, SEG_o = 0x5C, SEG_n = 0x54, SEG_E = 0x79, SEG_H = 0x76,
              SEG_I = 0x30, SEG_DASH = 0x40, COLON = 0x80;
uint8_t segs[4];

void setSegs(uint8_t a, uint8_t b, uint8_t c, uint8_t d) {
  if (segs[0] == a && segs[1] == b && segs[2] == c && segs[3] == d) return;
  segs[0] = a; segs[1] = b; segs[2] = c; segs[3] = d;
#if USE_TM1637
  tm.setSegments(segs);
#endif
}

void showClock(long seconds) {
  if (seconds < 0) seconds = 0;
  int hi, lo;
  if (seconds >= 3600) {           // HH:MM
    hi = min(seconds / 3600, 99L);
    lo = (seconds % 3600) / 60;
  } else {                         // MM:SS
    hi = seconds / 60;
    lo = seconds % 60;
  }
  setSegs(DIGITS[hi / 10], DIGITS[hi % 10] | COLON, DIGITS[lo / 10], DIGITS[lo % 10]);
}

void showDistraction(long seconds) {
  seconds = constrain(seconds, 0, 999);
  setSegs(SEG_d,
          seconds >= 100 ? DIGITS[seconds / 100] : 0,
          seconds >= 10 ? DIGITS[(seconds / 10) % 10] : 0,
          DIGITS[seconds % 10]);
}

#if !USE_TM1637
void refreshMux() {
  if (micros() - muxLast < 2000) return;
  muxLast = micros();
  const uint8_t digitOff = COMMON_ANODE ? LOW : HIGH;
  const uint8_t digitOn  = COMMON_ANODE ? HIGH : LOW;
  for (uint8_t d = 0; d < 4; d++) digitalWrite(DIGIT_PINS[d], digitOff);
  muxDigit = (muxDigit + 1) & 3;
  for (uint8_t s = 0; s < 8; s++) {
    bool lit = segs[muxDigit] & (1 << s);
    digitalWrite(SEG_PINS[s], (lit != (bool)COMMON_ANODE) ? HIGH : LOW);
  }
  digitalWrite(DIGIT_PINS[muxDigit], digitOn);
}
#endif

// ---------- Buzzer ----------
struct Note { uint16_t hz; uint16_t ms; };
const Note TUNE_DONE[] = {{784, 150}, {0, 50}, {988, 150}, {0, 50}, {1175, 150}, {0, 50}, {1568, 450}};
const uint8_t TUNE_DONE_LEN = sizeof(TUNE_DONE) / sizeof(TUNE_DONE[0]);
int8_t tuneIdx = -1;  // -1 = no tune playing
unsigned long tuneNoteEnd = 0;
bool buzzing = false;

void buzzerOn(uint16_t hz) {
#if BUZZER_ACTIVE
  (void)hz;
  digitalWrite(PIN_BUZZER, HIGH);
#else
  tone(PIN_BUZZER, hz);
#endif
  buzzing = true;
}

void buzzerOff() {
  if (!buzzing) return;
#if BUZZER_ACTIVE
  digitalWrite(PIN_BUZZER, LOW);
#else
  noTone(PIN_BUZZER);
#endif
  buzzing = false;
}

// ---------- State from the Pi ----------
int alarmActive = 0;
long distractionTime = 0;
long remainingTime = -1;      // -1 = not sent (team's 2-field format)
long lastRemaining = -1;
bool linkAlive = false;
unsigned long lastMessageMs = 0;

char line[32];
uint8_t lineLen = 0;

void handleLine(char *msg) {
  char *comma1 = strchr(msg, ',');
  if (!comma1) return;
  char *comma2 = strchr(comma1 + 1, ',');

  alarmActive = atoi(msg);
  distractionTime = atol(comma1 + 1);
  remainingTime = comma2 ? atol(comma2 + 1) : -1;
  lastMessageMs = millis();
  linkAlive = true;

  // Session just finished: play the tune once.
  if (remainingTime == 0 && lastRemaining > 0) {
    tuneIdx = 0;
    tuneNoteEnd = 0;
  }
  lastRemaining = remainingTime;

  Serial.print(F("Alarm: "));
  Serial.print(alarmActive);
  Serial.print(F(" | Distraction: "));
  Serial.println(distractionTime);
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

void updateOutputs() {
  unsigned long now = millis();

  if (linkAlive && now - lastMessageMs > WATCHDOG_MS) {
    linkAlive = false;
    alarmActive = 0;
    distractionTime = 0;
    tuneIdx = -1;
  }

  // Display
  if (!linkAlive) {
    setSegs(SEG_DASH, SEG_DASH, SEG_DASH, SEG_DASH);
  } else if (distractionTime > 0) {
    showDistraction(distractionTime);
  } else if (remainingTime == 0) {
    setSegs(SEG_d, SEG_o, SEG_n, SEG_E);
  } else if (remainingTime > 0) {
    showClock(remainingTime);
  } else {
    showDistraction(0);  // team's 2-field format: show "d  0"
  }

  // LED
  bool ledOn = false;
  if (linkAlive && alarmActive) ledOn = (now / 150) % 2 == 0;
  else if (linkAlive && distractionTime > 0) ledOn = true;
  digitalWrite(PIN_LED, ledOn ? HIGH : LOW);

  // Buzzer: alarm wins over the "done" tune.
  if (linkAlive && alarmActive) {
    tuneIdx = -1;
#if ALARM_PULSE
    if ((now / 300) % 2 == 0) { if (!buzzing) buzzerOn(ALARM_HZ); }
    else buzzerOff();
#else
    if (!buzzing) buzzerOn(ALARM_HZ);
#endif
  } else if (tuneIdx >= 0) {
    if ((long)(now - tuneNoteEnd) >= 0) {
      if (tuneIdx >= TUNE_DONE_LEN) {
        tuneIdx = -1;
        buzzerOff();
      } else {
        const Note &n = TUNE_DONE[tuneIdx++];
        if (n.hz) { buzzing = false; buzzerOn(n.hz); } else buzzerOff();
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
  noTone(PIN_BUZZER);
#if USE_TM1637
  tm.setBrightness(5, true);
#else
  for (uint8_t i = 0; i < 8; i++) pinMode(SEG_PINS[i], OUTPUT);
  for (uint8_t i = 0; i < 4; i++) pinMode(DIGIT_PINS[i], OUTPUT);
#endif
  setSegs(SEG_H, SEG_I, 0, 0);  // "HI" until the Pi starts talking
}

void loop() {
  readSerial();
  updateOutputs();
#if !USE_TM1637
  refreshMux();
#endif
}
