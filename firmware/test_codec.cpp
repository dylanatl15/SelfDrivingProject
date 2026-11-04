#include "esp32_car/codec.h"
#include <assert.h>
int main() {
  uint16_t q; float s, t;
  assert(parseCommand("$C,417,-12.50,0.800*DB", &q, &s, &t) && q == 417 && s == -12.5f && t == 0.8f);
  assert(!parseCommand("$C,417,-12.50,0.800*DC", &q, &s, &t));      // bad crc
  assert(!parseCommand("$C,417,-12.50*00", &q, &s, &t));           // wrong field count
  assert(!parseCommand("$C,417,-12.50,0.800*db", &q, &s, &t));     // lowercase hex
  assert(!parseCommand("garbage", &q, &s, &t));
  float us[4] = {1.23f, 0.45f, 4.0f, -1.0f};
  char out[128];
  formatTelemetry(out, sizeof out, 417, 0.842f, -11.75f, us, 0x02);
  assert(strcmp(out, "$T,417,0.842,-11.75,1.230,0.450,4.000,-1.000,02*DD\n") == 0);
  puts("codec ok");
}
