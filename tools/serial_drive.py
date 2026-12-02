"""Drive the ESP32 straight from a laptop over USB serial, no phone needed (protocol v1).

    pip install pyserial
    python serial_drive.py COM5 test        # scripted: steer sweep, then gentle fwd/back
    python serial_drive.py COM5 keys        # arrows/WASD live (Windows)
Needs src/selfdrive/link/protocol.py's CRC; it is inlined here so this file runs alone.
Close the Arduino serial monitor first. Wheels off the ground for the first run.
"""
import sys, time, serial

def crc8(b):
    c = 0
    for x in b:
        c ^= x
        for _ in range(8):
            c = ((c << 1) ^ 7) & 0xFF if c & 0x80 else (c << 1) & 0xFF
    return c

def frame(seq, steer_deg, throttle):
    p = f"C,{seq & 0xFFFF},{steer_deg:.2f},{throttle:.3f}"
    return f"${p}*{crc8(p.encode()):02X}\n".encode()

def run(port, segments):
    s = serial.Serial(port, 115200, timeout=0)
    time.sleep(2)  # the ESP32 resets when the port opens
    seq = 0
    for dur, st, th, label in segments:
        print(label); end = time.time() + dur
        while time.time() < end:
            seq += 1; s.write(frame(seq, st, th))
            line = s.readline()
            if line.startswith(b"$T"): last = line
            time.sleep(1 / 30)
    for _ in range(10): s.write(frame(0, 0, 0)); time.sleep(0.03)
    print("last telemetry:", last.decode().strip() if 'last' in dir() else None)

TEST = [(1, 0, 0, "idle"), (1.5, 28, 0, "full left"), (1.5, -28, 0, "full right"), (1, 0, 0, "centre"),
        (2, 0, 1.0, "forward (throttle 1.0 x THROTTLE_LIMIT)"), (1, 0, 0, "stop"),
        (2, 0, -1.0, "reverse"), (1, 0, 0, "stop")]

if __name__ == "__main__":
    port, mode = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "test"
    if mode == "test":
        run(port, TEST)
    else:
        import msvcrt
        s = serial.Serial(port, 115200, timeout=0); time.sleep(2); seq = 0; st = th = 0.0
        print("w/s throttle, a/d steer, space stop, q quit")
        while True:
            if msvcrt.kbhit():
                k = msvcrt.getwch()
                if k == "q": break
                st, th = {"a": (28, th), "d": (-28, th), " ": (0, 0)}.get(k, (st, th))
                th = {"w": 1.0, "s": -1.0}.get(k, th)
            seq += 1; s.write(frame(seq, st, th)); time.sleep(1 / 30)
