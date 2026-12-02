// ESP32 firmware for the self-driving car: serial protocol v1 (docs/protocol.md).
// Phone -> "$C,seq,steer_deg,throttle*CRC"   ESP32 -> "$T,...*CRC" at 30 Hz.
// Steering +left. Throttle +forward. No valid $C for 200 ms => drive cut (FAILSAFE).
//
// EDIT THE CONFIG BLOCK BELOW to match the wiring before flashing.

#include "codec.h"

// ---------------- CONFIG ----------------
const int PIN_STEER = 18;            // steering servo signal wire  <-- CHECK
const int PIN_ESC   = 19;            // ESC signal wire             <-- CHECK
// HC-SR04 pins in order front, left, right, back. -1 = not fitted (sends -1.000).
//                                   front left right back
const int PIN_US_TRIG[4] = {14, 25, 26, 27};
const int PIN_US_ECHO[4] = {32, 34, 35, 36};   // ECHO must be level-shifted to 3.3 V (34/35/36 are input-only)

// Measured on this car with the old sketch (microseconds).
const int STEER_CENTER_US = 1485;
// Measured on the car 2026-11-13 after the servo was rotated 180 deg: these ends steer correctly.
const int STEER_LEFT_US   = 1240;    // pulse at full left lock
const int STEER_RIGHT_US  = 1705;    // pulse at full right lock
const float MAX_STEER_DEG = 28.0f;   // MUST equal max_steer_deg in the phone app. Measure it.

const int ESC_NEUTRAL_US = 1500;
const int ESC_FWD_US     = 2000;     // full forward
const int ESC_REV_US     = 1000;     // full reverse
// Scales every throttle command (1.0 = full range). 0.05 = 5%: slow and controlled for first tests.
const float THROTTLE_LIMIT = 0.05f;
const float STEER_SLEW_DEG_S = 200.0f; // limits servo speed, which softens its current spike (0 = off)
// Pulse offset from neutral at which the motor actually starts to turn (the ESC's dead band).
// Any non-zero throttle jumps past it. Raise if small commands still do nothing, lower if the car lurches.
const int ESC_START_US = 60;
// Most car ESCs treat the first reverse push as BRAKE and only reverse after a pass through neutral.
// Entering the reverse side, we send a short reverse blip, then neutral, then the real command. 0 = off.
const uint32_t ESC_REV_ARM_MS = 150;
// Reverse side tuning (the ESC's reverse is usually weaker with a wider dead band). Neutral defaults.
const int   ESC_START_REV_US = 60;      // dead-band pulse offset on the reverse side
const float REV_SIDE_GAIN    = 1.0f;    // extra scale on the reverse side
const int   KICK_US          = 0;       // extra offset for KICK_MS when starting from rest in reverse
const uint32_t KICK_MS       = 150;
const float RAMP_PER_S = 2.0f;       // throttle ramp after failsafe/arming, units per second

const uint32_t FAILSAFE_MS = 200;    // protocol requirement
const uint32_t TELEMETRY_MS = 33;
const uint32_t US_PERIOD_MS = 50;    // one sensor per slot, round-robin
// ----------------------------------------

#if ESP_ARDUINO_VERSION_MAJOR >= 3
  #define PWM_ATTACH(pin) ledcAttach(pin, 50, 16)
  #define PWM_WRITE(pin, duty) ledcWrite(pin, duty)
#else
  #define PWM_ATTACH(pin) do { ledcSetup((pin) == PIN_STEER ? 0 : 1, 50, 16); ledcAttachPin(pin, (pin) == PIN_STEER ? 0 : 1); } while (0)
  #define PWM_WRITE(pin, duty) ledcWrite((pin) == PIN_STEER ? 0 : 1, duty)
#endif

static void writeUs(int pin, int us) { PWM_WRITE(pin, (uint32_t)((uint64_t)us * 65535 / 20000)); }

static char rxBuf[96];
static size_t rxLen = 0;
static bool rxOverflow = false;

static uint16_t lastSeq = 0;
static float steerCmd = 0, throttleCmd = 0;   // latest accepted command
static float steerOut = 0;                    // slew-limited steering actually sent to the servo
static float throttleOut = 0;                 // after ramp
static uint8_t revPhase = 0; static uint32_t revT = 0; static bool revReady = false;
static uint32_t lastCmdMs = 0, lastTelMs = 0, lastLoopMs = 0, lastUsMs = 0;
static bool haveCmd = false;
static float us[4] = {-1, -1, -1, -1};
static uint8_t usIdx = 0;
static bool usTimeout = false;

static int steerToUs(float deg) {
  if (deg > MAX_STEER_DEG) deg = MAX_STEER_DEG;
  if (deg < -MAX_STEER_DEG) deg = -MAX_STEER_DEG;
  float f = deg / MAX_STEER_DEG;                       // +1 left
  return f >= 0 ? (int)(STEER_CENTER_US + f * (STEER_LEFT_US - STEER_CENTER_US))
                : (int)(STEER_CENTER_US - f * (STEER_RIGHT_US - STEER_CENTER_US));
}

static int throttleToUs(float t) {
  if (t > 1) t = 1;
  if (t < -1) t = -1;
  t *= THROTTLE_LIMIT;                                     // 5% of the command
  if (t < 0) t *= REV_SIDE_GAIN;
  if (fabsf(t) < 0.0005f) return ESC_NEUTRAL_US;
  float full = (t > 0 ? ESC_FWD_US - ESC_NEUTRAL_US : ESC_NEUTRAL_US - ESC_REV_US);
  float start = t > 0 ? ESC_START_US : ESC_START_REV_US;
  float off = start + fabsf(t) * (full - start);           // dead band .. full range
  return ESC_NEUTRAL_US + (int)(t > 0 ? off : -off);
}

static void pollUltrasonic(uint32_t now) {
  if (now - lastUsMs < US_PERIOD_MS) return;
  lastUsMs = now;
  uint8_t i = usIdx;
  usIdx = (usIdx + 1) & 3;
  if (PIN_US_TRIG[i] < 0 || PIN_US_ECHO[i] < 0) { us[i] = -1; return; }
  digitalWrite(PIN_US_TRIG[i], LOW); delayMicroseconds(2);
  digitalWrite(PIN_US_TRIG[i], HIGH); delayMicroseconds(10);
  digitalWrite(PIN_US_TRIG[i], LOW);
  unsigned long d = pulseIn(PIN_US_ECHO[i], HIGH, 24000);  // ~4 m
  if (d == 0) { us[i] = -1; usTimeout = true; }
  else { us[i] = d * 0.000343f / 2.0f; usTimeout = false; }
}

static void handleLine(uint32_t now) {
  rxBuf[rxLen] = 0;
  uint16_t seq; float st, th;
  if (parseCommand(rxBuf, &seq, &st, &th)) {
    lastSeq = seq; steerCmd = st; throttleCmd = th; lastCmdMs = now; haveCmd = true;
  }
}

void setup() {
  Serial.begin(115200);
  PWM_ATTACH(PIN_STEER);
  PWM_ATTACH(PIN_ESC);
  writeUs(PIN_STEER, STEER_CENTER_US);
  writeUs(PIN_ESC, ESC_NEUTRAL_US);
  for (int i = 0; i < 4; i++) {
    if (PIN_US_TRIG[i] >= 0) { pinMode(PIN_US_TRIG[i], OUTPUT); pinMode(PIN_US_ECHO[i], INPUT); }
  }
  lastLoopMs = millis();
  // Print nothing else on this port: it carries only protocol frames.
}

void loop() {
  uint32_t now = millis();

  while (Serial.available()) {
    char c = (char)Serial.read();
    if (c == '\n') {
      if (!rxOverflow && rxLen > 0) handleLine(now);
      rxLen = 0; rxOverflow = false;
    } else if (c != '\r') {
      if (rxLen < sizeof rxBuf - 1) rxBuf[rxLen++] = c; else rxOverflow = true;
    }
  }

  pollUltrasonic(now);

  bool failsafe = !haveCmd || (now - lastCmdMs > FAILSAFE_MS);
  float dt = (now - lastLoopMs) / 1000.0f;
  lastLoopMs = now;
  if (failsafe) {
    throttleOut = 0;                       // drive cut; steering holds its last position
  } else {
    float target = throttleCmd > 1 ? 1 : (throttleCmd < -1 ? -1 : throttleCmd);
    float step = RAMP_PER_S * dt;
    bool sameSign = throttleOut == 0 || (target >= 0) == (throttleOut > 0);
    // Ramp up in magnitude; cuts, brakes and reversals take effect at once.
    if (sameSign && fabsf(target) > fabsf(throttleOut) + step) throttleOut += (target > 0 ? step : -step);
    else throttleOut = target;
  }
  if (haveCmd) {
    float maxStep = STEER_SLEW_DEG_S * dt;
    float d = steerCmd - steerOut;
    if (STEER_SLEW_DEG_S > 0 && d > maxStep) steerOut += maxStep;
    else if (STEER_SLEW_DEG_S > 0 && d < -maxStep) steerOut -= maxStep;
    else steerOut = steerCmd;
    writeUs(PIN_STEER, steerToUs(steerOut));
  }
  float u = throttleOut;                                   // negative = the ESC's reverse side
  int escUs = throttleToUs(u);
  if (u > -0.0005f) { revPhase = 0; revReady = false; }
  else if (!revReady && ESC_REV_ARM_MS > 0) {
    if (revPhase == 0) { revPhase = 1; revT = now; }
    if (revPhase == 1) {
      escUs = ESC_NEUTRAL_US - ESC_START_US - 40;            // brake blip
      if (now - revT >= ESC_REV_ARM_MS) { revPhase = 2; revT = now; }
    } else {
      escUs = ESC_NEUTRAL_US;                                // neutral gap
      if (now - revT >= ESC_REV_ARM_MS) { revReady = true; revPhase = 0; }
    }
  }
  // Kick-start: a short stronger pulse when leaving rest on the reverse side.
  static uint32_t kickT = 0; static bool wasMoving = false;
  bool moving = escUs < ESC_NEUTRAL_US;
  if (moving && !wasMoving) kickT = now;
  wasMoving = moving;
  if (moving && now - kickT < KICK_MS) escUs -= KICK_US;
  writeUs(PIN_ESC, escUs);

  if (now - lastTelMs >= TELEMETRY_MS) {
    lastTelMs = now;
    uint8_t flags = 0x02;                  // NO_ENCODER: speed is not measured
    if (failsafe) flags |= 0x01;
    if (usTimeout) flags |= 0x08;
    char out[128];
    int n = formatTelemetry(out, sizeof out, lastSeq, 0.0f, haveCmd ? steerOut : 0.0f, us, flags);
    if (n > 0) Serial.write((const uint8_t*)out, n);
  }
}
