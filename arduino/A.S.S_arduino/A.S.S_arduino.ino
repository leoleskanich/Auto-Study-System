const int buzzer = 8;

int alarmActive = 0;
int distractionTime = 0;

void setup() {
  Serial.begin(9600);
  pinMode(buzzer, OUTPUT);
  noTone(buzzer);
}

void loop() {
  if (Serial.available() > 0) {

    String message = Serial.readStringUntil('\n');
    message.trim();

    int comma = message.indexOf(',');

    if (comma != -1) {
      alarmActive = message.substring(0, comma).toInt();
      distractionTime = message.substring(comma + 1).toInt();

      if (alarmActive == 1) {
        tone(buzzer, 1000);
      } else {
        noTone(buzzer);
      }

      Serial.print("Alarm: ");
      Serial.print(alarmActive);
      Serial.print(" | Distraction: ");
      Serial.println(distractionTime);
    }
  }
}