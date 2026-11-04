// Protocol v1 codec (docs/protocol.md). Plain C++, no Arduino dependency, so it is
// tested on the host against the frames pinned in tests/test_protocol.py.
#pragma once
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

inline uint8_t crc8(const char* data, size_t n) {
  uint8_t crc = 0;
  for (size_t i = 0; i < n; i++) {
    crc ^= (uint8_t)data[i];
    for (int b = 0; b < 8; b++) crc = (crc & 0x80) ? (uint8_t)((crc << 1) ^ 0x07) : (uint8_t)(crc << 1);
  }
  return crc;
}

// Parse "$C,<seq>,<steer_deg>,<throttle>*<CRC>" (line has no newline). False = drop silently.
inline bool parseCommand(const char* line, uint16_t* seq, float* steerDeg, float* throttle) {
  size_t len = strlen(line);
  if (len < 8 || line[0] != '$') return false;
  const char* star = strrchr(line, '*');
  if (!star || (size_t)(line + len - star) != 3) return false;  // exactly two hex digits after '*'
  char hex[3] = {star[1], star[2], 0};
  char* end = nullptr;
  unsigned given = strtoul(hex, &end, 16);
  if (*end != 0) return false;
  for (int i = 1; i <= 2; i++) {  // uppercase hex only, as the spec says
    char c = star[i];
    if (!((c >= '0' && c <= '9') || (c >= 'A' && c <= 'F'))) return false;
  }
  size_t plen = (size_t)(star - line) - 1;
  if (plen >= 64 || given != crc8(line + 1, plen)) return false;
  char p[64];
  memcpy(p, line + 1, plen);
  p[plen] = 0;
  if (p[0] != 'C' || p[1] != ',') return false;
  char* f[3];
  char* s = p + 2;
  for (int i = 0; i < 3; i++) {
    f[i] = s;
    char* comma = strchr(s, ',');
    if (i < 2) {
      if (!comma) return false;
      *comma = 0;
      s = comma + 1;
    } else if (comma) return false;  // too many fields
  }
  char* e;
  long q = strtol(f[0], &e, 10);
  if (e == f[0] || *e || q < 0 || q > 65535) return false;
  float st = strtof(f[1], &e);
  if (e == f[1] || *e) return false;
  float th = strtof(f[2], &e);
  if (e == f[2] || *e) return false;
  if (!(st == st) || !(th == th)) return false;  // NaN
  *seq = (uint16_t)q; *steerDeg = st; *throttle = th;
  return true;
}

// Writes "$T,...*CC\n" into out. Ultrasonic values < 0 are sent as -1.000.
inline int formatTelemetry(char* out, size_t cap, uint16_t seq, float v, float steerDeg,
                           const float us[4], uint8_t flags) {
  char p[120];
  int n = snprintf(p, sizeof p, "T,%u,%.3f,%.2f,%.3f,%.3f,%.3f,%.3f,%02X", (unsigned)seq, v, steerDeg,
                   us[0] < 0 ? -1.0f : us[0], us[1] < 0 ? -1.0f : us[1],
                   us[2] < 0 ? -1.0f : us[2], us[3] < 0 ? -1.0f : us[3], (unsigned)flags);
  if (n <= 0 || (size_t)n >= sizeof p) return 0;
  return snprintf(out, cap, "$%s*%02X\n", p, crc8(p, (size_t)n));
}
