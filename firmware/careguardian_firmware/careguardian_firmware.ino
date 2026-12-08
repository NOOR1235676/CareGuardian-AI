// CareGuardian AI - Arduino UNO firmware v1
// Serial: 115200 baud, newline-terminated messages
// Arduino -> PC : D,<distance_cm>,<millis> | E,NO_ECHO | OK | K,<cmd> | E,BAD_CMD | READY
// PC -> Arduino : L,<1-4>,<0|1|2|3>  (off / on / slow blink / fast blink)
//                 B,<0|1>            (buzzer off / on)
//                 A,0                (all actuators off)
//                 P                  (heartbeat -> OK)

const uint8_t TRIG_PIN   = 9;
const uint8_t ECHO_PIN   = 10;
const uint8_t BUZZER_PIN = 8;
const uint8_t LED_PINS[4] = {2, 3, 4, 5};   // 1=Water 2=Food 3=Nurse 4=Urgent

const unsigned long SAMPLE_INTERVAL_MS = 100;     // 10 Hz
const unsigned long ECHO_TIMEOUT_US    = 25000UL; // ~4.3 m max range
const unsigned long SLOW_BLINK_MS      = 500;
const unsigned long FAST_BLINK_MS      = 120;

uint8_t ledMode[4] = {0, 0, 0, 0};  // 0 off, 1 on, 2 slow blink, 3 fast blink
unsigned long lastSample = 0;

char cmdBuf[24];
uint8_t cmdLen = 0;
bool cmdOverflow = false;

void setup() {
  Serial.begin(115200);
  pinMode(TRIG_PIN, OUTPUT);
  digitalWrite(TRIG_PIN, LOW);
  pinMode(ECHO_PIN, INPUT);
  pinMode(BUZZER_PIN, OUTPUT);
  digitalWrite(BUZZER_PIN, LOW);
  pinMode(LED_BUILTIN, OUTPUT);
  for (uint8_t i = 0; i < 4; i++) {
    pinMode(LED_PINS[i], OUTPUT);
    digitalWrite(LED_PINS[i], LOW);
  }
  Serial.println(F("READY"));
}

void loop() {
  readCommands();

  unsigned long now = millis();
  if (now - lastSample >= SAMPLE_INTERVAL_MS) {
    lastSample = now;
    sendDistance();
  }

  updateLeds(millis());
}

// ---------- Sensor ----------
void sendDistance() {
  digitalWrite(TRIG_PIN, LOW);
  delayMicroseconds(2);
  digitalWrite(TRIG_PIN, HIGH);
  delayMicroseconds(10);
  digitalWrite(TRIG_PIN, LOW);

  unsigned long duration = pulseIn(ECHO_PIN, HIGH, ECHO_TIMEOUT_US);
  if (duration == 0) {
    Serial.println(F("E,NO_ECHO"));
    return;
  }
  float cm = duration * 0.0343 / 2.0;
  Serial.print(F("D,"));
  Serial.print(cm, 1);
  Serial.print(',');
  Serial.println(millis());
}

// ---------- LEDs ----------
void updateLeds(unsigned long now) {
  bool slowPhase = (now / SLOW_BLINK_MS) % 2;
  bool fastPhase = (now / FAST_BLINK_MS) % 2;
  bool anyOn = false;

  for (uint8_t i = 0; i < 4; i++) {
    bool on = false;
    switch (ledMode[i]) {
      case 1: on = true;      break;
      case 2: on = slowPhase; break;
      case 3: on = fastPhase; break;
    }
    digitalWrite(LED_PINS[i], on ? HIGH : LOW);
    if (on) anyOn = true;
  }
  // Built-in "L" LED mirrors the alert LEDs, so commands can be tested without wiring
  digitalWrite(LED_BUILTIN, anyOn ? HIGH : LOW);
}

void allOff() {
  for (uint8_t i = 0; i < 4; i++) ledMode[i] = 0;
  digitalWrite(BUZZER_PIN, LOW);
}

// ---------- Commands ----------
void readCommands() {
  while (Serial.available() > 0) {
    char c = Serial.read();
    if (c == '\r') continue;
    if (c == '\n') {
      cmdBuf[cmdLen] = '\0';
      if (cmdOverflow) {
        Serial.println(F("E,BAD_CMD"));
      } else if (cmdLen > 0) {
        handleCommand(cmdBuf);
      }
      cmdLen = 0;
      cmdOverflow = false;
    } else if (cmdLen < sizeof(cmdBuf) - 1) {
      cmdBuf[cmdLen++] = c;
    } else {
      cmdOverflow = true;  // line too long: discard until newline
    }
  }
}

void ack(const char *cmd) {
  Serial.print(F("K,"));
  Serial.println(cmd);
}

void handleCommand(char *cmd) {
  int a, b;

  if (strcmp(cmd, "P") == 0) {
    Serial.println(F("OK"));
    return;
  }
  if (cmd[0] == 'L' && sscanf(cmd, "L,%d,%d", &a, &b) == 2 &&
      a >= 1 && a <= 4 && b >= 0 && b <= 3) {
    ledMode[a - 1] = b;
    ack(cmd);
    return;
  }
  if (cmd[0] == 'B' && sscanf(cmd, "B,%d", &a) == 1 && (a == 0 || a == 1)) {
    digitalWrite(BUZZER_PIN, a ? HIGH : LOW);
    ack(cmd);
    return;
  }
  if (strcmp(cmd, "A,0") == 0) {
    allOff();
    ack(cmd);
    return;
  }
  Serial.println(F("E,BAD_CMD"));
}
