# ESP32 firmware (protocol v1)

`esp32_car/` is an Arduino sketch implementing `docs/protocol.md`: it reads `$C` commands,
drives the steering servo and ESC, and sends `$T` telemetry at 30 Hz. No `$C` for 200 ms
cuts the drive and sets the FAILSAFE flag. `codec.h` has no Arduino dependency;
`test_codec.cpp` checks it on the host against the two frames pinned in `tests/test_protocol.py`:

    g++ -std=c++17 -o /tmp/tc test_codec.cpp && /tmp/tc

The sketch itself has not been compiled in CI (no Arduino toolchain on the dev box). Set the
pins and `MAX_STEER_DEG` at the top of `esp32_car.ino` before flashing.
