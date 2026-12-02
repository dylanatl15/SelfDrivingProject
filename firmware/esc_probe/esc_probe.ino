// ESC bench probe. Open the Arduino Serial Monitor at 115200, "Newline" line ending.
// Type a pulse width in microseconds and press Enter:  1500 = neutral, 1600 = forward, 1400 = reverse.
//   n         -> neutral (1500)           a  -> auto sweep: neutral 3 s, then 1500..2000 up and 1500..1000 down
//   p <pin>   -> change the ESC pin       any value 900..2100 is sent as-is, held until you type another.
// Output stays neutral at boot. Wheels OFF the ground.
int PIN_ESC = 19;
int cur = 1500;
static void out(int us) { cur = us; ledcWrite(PIN_ESC, (uint32_t)((uint64_t)us * 65535 / 20000)); Serial.printf("pin %d -> %d us\n", PIN_ESC, us); }
static void attach() {
#if ESP_ARDUINO_VERSION_MAJOR >= 3
  ledcAttach(PIN_ESC, 50, 16);
#else
  ledcSetup(1, 50, 16); ledcAttachPin(PIN_ESC, 1);
#endif
}
void setup() { Serial.begin(115200); attach(); out(1500); Serial.println("ready, neutral. Type a pulse in us."); }
static void sweep() {
  Serial.println("sweep: neutral 3 s"); out(1500); delay(3000);
  for (int us = 1500; us <= 2000; us += 20) { out(us); delay(500); if (Serial.available()) { out(1500); return; } }
  out(1500); delay(2000);
  for (int us = 1500; us >= 1000; us -= 20) { out(us); delay(500); if (Serial.available()) { out(1500); return; } }
  out(1500); Serial.println("sweep done");
}
void loop() {
  if (!Serial.available()) return;
  String l = Serial.readStringUntil('\n'); l.trim();
  if (l == "n") out(1500);
  else if (l == "a") sweep();
  else if (l.startsWith("p ")) { PIN_ESC = l.substring(2).toInt(); attach(); out(1500); }
  else { int v = l.toInt(); if (v >= 900 && v <= 2100) out(v); else Serial.println("?"); }
}
