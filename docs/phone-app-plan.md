# Phone app, hub and web app: build plan

Status: plan, 2026-10-02. Nothing here is built yet. This document is written so the build can
proceed without re-deriving the decisions: each section says what to build, the choice made, and
why. Where a later finding contradicts this plan, fix the plan in the same commit as the code.

## 0. Decisions at a glance

| Question | Decision | Why, in one line |
|---|---|---|
| Who builds what | Claude builds the Android app, the hub server and the web app | user, 2026-10-02 |
| Language | Kotlin everywhere new: Android app, hub server, shared core | one codebase for the phone's local server and the remote hub; types shared |
| Policy runtime | ONNX Runtime for Android, CPU, 1 thread | the same runtime `link/phone.py` was verified with |
| Model shipping | an ONNX file plus a JSON bundle of every constant, read at runtime | swap models without a rebuild; no constants copied by hand |
| Port target | `src/selfdrive/link/phone.py`, line for line | it already drives as well as the simulator (`docs/phone-loop.md`) |
| Port check | golden vectors dumped from Python, replayed in Kotlin JVM tests | catches every porting bug before the car moves |
| Manual control | PS4 DualShock 4 paired to the phone by Bluetooth, plus web joystick | no network in the safety path; the web is the second option |
| Remote access | phone dials out to `wss://car.dylantamayo.dev` through the existing Cloudflare Tunnel | no port forwarding into WSL2; the phone is never addressed directly |
| Offline backup | the phone always runs the same web app and API on its own port 8080 | a laptop on the phone's hotspot needs nothing else |
| Video, online | H.264 from the phone's hardware encoder, sent over WebSocket, decoded with WebCodecs in the browser | WebRTC media needs UDP, which the tunnel does not carry |
| Video, fallback | JPEG frames over the same socket | WebCodecs needs HTTPS; the offline page is plain HTTP |
| Viewing / control | viewing public (switchable), controls need login | user, 2026-10-02 |
| ESP32 protocol | v1 unchanged | everything new is phone ↔ web, not phone ↔ ESP32 |

I first suggested WebRTC for video. It is dropped: WebRTC media needs UDP to the server, the
server sits behind a Cloudflare Tunnel (HTTP and WebSocket only) inside WSL2's NAT, and the
Android WebRTC library is the heaviest dependency the app would carry. H.264 over WebSocket costs
about 0.2-0.5 s of latency, which is fine for watching and for setting goals. Driving by hand
goes through the gamepad on the phone, so video latency never sits in a control loop. If remote
video ever needs to be sub-200 ms, Cloudflare Realtime (a hosted WebRTC SFU) is the upgrade path.

## 1. What exists and what this adds

Already in the repo, and the build must follow it:

- `docs/protocol.md`: serial frames, CRC8, the 200 ms failsafe. **Frozen.**
- `docs/phone-loop.md`: the per-step order and every input formula. The master spec.
- `docs/memory-ring.md`, `docs/goal-block.md`, `docs/shield.md`: the pieces, each with worked rules.
- `src/selfdrive/link/phone.py`: the reference controller. `PhoneController.observe` then `act`.
- `src/selfdrive/link/phone_check.py`: runs phone.py against the simulator (drive and shadow modes).
- `src/selfdrive/export/to_onnx.py`: export. Input `observation` float32 `[batch, N]`, output
  `action` `[batch, 2]` = `[steer, throttle]`, tanh already applied. Opset 17, single file.
- Demo model: `runs/exports/waypoint_s2_patience_seed1_9500000.onnx` (120 inputs), run with the
  shield and back-out of `configs/env_waypoint_demo.yaml`. `runs/` and `*.onnx` are gitignored.

Not specified anywhere yet, and designed here:

1. Turning an ARCore depth image into the 8 depth buckets (section 7.4). phone.py takes the
   buckets as given.
2. Everything outside the policy loop: modes, gamepad, remote control, video, hub, web app.

Docs to update when the app lands: `README.md` and `CLAUDE.md` both say teammates build the
Android app and that constants are "mirrored by hand". After this plan, the app reads them from
the bundle.

## 2. Architecture

```
                         Cloudflare (TLS)          your server (docker, WSL2)
 browsers  ◄──── HTTPS / WSS ────►  tunnel  ◄────►  carhub  (Kotlin, Ktor)
 (public view,                                       │  static web app, login,
  logged-in control)                                 │  relay + fan-out
                                                     ▲
                                                     │ two outbound WSS sockets:
                                                     │ /ws/car (control, state)
                                                     │ /ws/car/video (video)
 ┌───────────────────────── Galaxy S21 FE ───────────┴───────────────────────────┐
 │ GL thread: ARCore update ─► pose history, depth image, camera image           │
 │ depth worker: depth image ─► 8 buckets + fresh flags                          │
 │ video worker: camera image ─► H.264 (MediaCodec) / JPEG                       │
 │ serial thread: USB-CDC lines ─► latest $T                                     │
 │ gamepad (DS4, Bluetooth) ─► input events                                      │
 │ CONTROL THREAD, 30 Hz: snapshot ─► PhoneController (port of phone.py) ─►      │
 │      policy + shield ─► mode arbiter ─► $C ─► USB                             │
 │ local server :8080 (same web app, same API) for offline use                   │
 └──────────────────────────────────────┬────────────────────────────────────────┘
                                        │ USB-OTG, protocol v1, 115200 8N1
                                      ESP32 ─► servo, motor; ultrasonics ─► $T
```

The **control thread** is the only writer of `$C`. Every other thread publishes its newest
result into a snapshot the control thread reads. A stalled ARCore, network or encoder can make
the control thread stop the car, but can never stop it from sending `$C`.

## 3. Repository layout

New top-level Gradle multi-project `car/`, next to the Python `src/`:

```
car/
  settings.gradle.kts, build.gradle.kts, gradle/libs.versions.toml, gradlew
  core/        JVM library, no Android imports
               protocol/   CRC8, $C/$T codec
               policy/     ObsBuilder, MemoryRing, GoalBlock, Patience, Shield, Unstick,
                           SpeedEstimator, FloorPose, PhoneController, ModelBundle
               control/    ModeArbiter, watchdogs, ManualInput
               link/       carlink v1 message types (kotlinx.serialization), video framing
  hub/         JVM library: the browser-facing API (Ktor routes, auth, lease, fan-out),
               used by both the server and the phone's local server
  server/      JVM application: Ktor main, the remote-car endpoint, Dockerfile
  android/     the app: ARCore, depth, video, serial, gamepad, uplink, UI
  web/         static web app (HTML, JS modules, CSS), no build step. Gradle copies it into
               server resources and the APK's assets, so both serve the same files.
```

Python additions under `src/selfdrive/export/` and `src/selfdrive/link/` (section 5), with tests.

Versions to pin in `libs.versions.toml` at setup (latest stable at that time): Kotlin 2.x,
Android Gradle Plugin 8.x, Gradle 8.x, JDK 17 (already installed), compileSdk/targetSdk 35,
minSdk 29 (one known phone, Android 14+). Libraries: `com.google.ar:core`,
`com.microsoft.onnxruntime:onnxruntime-android` (and `onnxruntime` for JVM tests),
`com.github.mik3y:usb-serial-for-android` (via JitPack), Ktor server (CIO engine on the phone,
Netty or CIO on the server), Ktor client or OkHttp for the uplink, kotlinx.serialization,
kotlinx.coroutines, JUnit 5.

## 4. Toolchain and device setup

1. **Android SDK in WSL2.** None is installed. Download the command-line tools into
   `~/Android/Sdk`, then `sdkmanager "platform-tools" "platforms;android-35" "build-tools;35.0.0"`
   and accept the licences. Set `ANDROID_HOME`. Build with `./gradlew :android:assembleDebug`.
2. **Installing on the phone: wireless debugging.** The phone's USB-C port belongs to the ESP32
   once the phone is on the car, so wireless debugging is needed anyway. Phone: Developer
   options → Wireless debugging → Pair with code. WSL2: `adb pair <ip>:<pair-port> <code>`,
   then `adb connect <ip>:<port>`. WSL2's NAT allows outbound connections to the LAN, so this
   works from WSL. The user does the pairing once.
3. **Server.** Docker is running. The tunnel is the `cloudflared` service in
   `/home/dylan/my-server/dylantamayo/docker-compose.yml` (not a git repo), started with a
   token, so public hostnames live in the Cloudflare Zero Trust dashboard. **The user adds
   `car.dylantamayo.dev` → `http://carhub:8080` there.** Check the zone's Rocket Loader is off
   for that hostname; it rewrites script tags. (Email obfuscation is zone-wide but harmless here.)

## 5. Python side: model bundle, golden vectors, log replay

These change no published interface: the protocol and `ObsConfig` stay as they are.

### 5.1 Model bundle exporter: `python -m selfdrive.export.bundle`

```
--onnx runs/exports/waypoint_s2_patience_seed1_9500000.onnx
--env configs/env_waypoint_demo.yaml          # supplies the shield and goal sections
--check-run runs/waypoint_s2_patience_seed1   # asserts obs section == the run's env_config.txt
--out car/android/src/main/assets/models/demo
```

Writes `<name>.onnx` (copied) and `<name>.json`:

```json
{
  "schema": 1,
  "name": "waypoint_s2_patience_seed1_9500000",
  "onnx_sha256": "...",
  "obs_size": 120,
  "dt": 0.0333,
  "obs":   { "n_depth": 8, "n_ultrasonic": 4, "frame_stack": 4,
             "norm_depth_max": 5.0, "norm_ultra_max": 4.0, "norm_speed_max": 1.5,
             "norm_steer_max": 0.4887, "memory_sectors": 24, "memory_seconds": 3.0,
             "norm_memory_max": 5.0, "goal_block": true, "norm_goal_max": 15.0,
             "goal_patience": true, "norm_patience_max": 10.0, "patience_gain": 0.25 },
  "depth": { "fov_deg": 69.0, "n_buckets": 8, "max_range": 5.0, "min_range": 0.15,
             "mount_forward": 0.18, "speed_ref": 0.3 },
  "ultrasonic": { "names": ["front","left","right","back"], "max_range": 4.0,
                  "mounts": [[0.18,0.0],[0.0,0.1],[0.0,-0.1],[-0.18,0.0]],
                  "angles_deg": [0,90,-90,180] },
  "car":   { "max_steer_deg": 28.0, "max_speed_fwd": 1.5, "max_speed_rev": 0.6 },
  "shield": { "enabled": true, "margin": 0.12, "horizon": 0.45, "floor": 0.05, "brake": 0.3,
              "slack": 0.05, "unstick_after": 1.0, "unstick_for": 1.0,
              "unstick_throttle": 0.5, "unstick_speed": 0.1 },
  "goal":  { "radius": 0.5 }
}
```

The values above are the demo config, read on 2026-10-02. Note that the demo shield is **not**
`docs/shield.md`'s defaults (margin 0.12, not 0.15; horizon 0.45, not 0.5; floor 0.05, not 0).
Take every constant from the bundle; never hard-code one in Kotlin. Mounts and names come from
`UltrasonicArray(cfg.ultrasonic)`, the way phone.py builds them. Add a Python test that the
exporter's output for the demo config has exactly these keys. The app refuses to load a bundle
whose `obs_size` disagrees with the size computed from its `obs` block, or with the ONNX input.

The ONNX and JSON are committed into `car/android/src/main/assets/models/` with a
`!car/**/*.onnx` exception in `.gitignore`. It is 390 KB, and the app must build from a clean
clone.

### 5.2 Golden vectors: `phone_check --dump golden.jsonl`

Add a `--dump PATH` option to `link/phone_check.py` (drive mode). Per control step, write one
JSON line with **what the phone received** and **what it produced**:

```
in:  seed, step, start, now, dt, tline ($T line exactly as decoded, as a string),
     depth {ranges[8], fresh[8], fov, stamp, pose{tx..qw,tracking}},
     pose {tx,ty,tz,qx,qy,qz,qw,tracking}, pin [x,y,z] | null,
     max_steer_deg, has_encoder
out: obs[120], action_raw[2], sent[2], shield_did, cline ($C line as bytes→str)
```

Generate a few short episodes (for example 6 seeds × 300 steps: encoder on and off, a
`max_steer_deg` other than 28, at least one tracking loss and one goal change, and back-out
triggered). Commit the file to `car/core/src/test/resources/golden/` (gzipped, a few MB).
`tests/test_phone.py` gains a check that the dump is reproducible.

### 5.3 Device log replay: `python -m selfdrive.link.phone_replay LOG`

The app writes the same per-step record to its own log (section 7.13). This tool feeds a phone
log's inputs through Python's `PhoneController` and reports any step where the Kotlin `obs` or
`$C` differs. Golden vectors prove the port on simulated inputs; this proves it on real ones,
where timing, rounding and tracking behave differently.

## 6. `core`: the port of phone.py

Port class by class, keeping names recognisable: `ArPose.floorPose`, `DepthImage`,
`PhoneController.observe/act`, `ObsBuilder.frame/reset/push/goal`, `EgoMemory.insert/ring`,
`GoalPatience`, `shieldThrottle`, `reportedDistances`, `Unstick.step`. Read the Python source of
each (`envs/obs.py`, `envs/memory.py`, `envs/goals.py`, `envs/shield.py`) while porting. The docs
are summaries; the code is what the model trained on.

Compute in `Double` and convert the final observation to `FloatArray`, as Python does in float64
and casts at the end.

### 6.1 Things that will bite

1. **Float formatting in `$C`.** Python `f"{x:.2f}"` rounds the exact binary value half to even.
   Java `String.format` rounds half up, and gives `0.13` where Python gives `0.12` for 0.125.
   Use `BigDecimal(x).setScale(n, RoundingMode.HALF_EVEN).toPlainString()`. Python also keeps
   the sign of a negative value that rounds to zero (`-0.001` → `-0.00`), and BigDecimal drops
   it, so add the `-` back in that case. Always format with `Locale.ROOT` semantics: no comma
   decimals. The golden `cline` comparison is byte-exact and catches all of this.
2. **`-1.000` ultrasonic.** It reads as 4.0 (`ultrasonic.max_range`) in the observation **and**
   the shield, but stays `-1.0` for the memory ring's "skip" rule and its "changed" comparison
   (phone.py keeps `raw` and `ultra` apart).
3. **"Changed" compares with the previous control step**, not the previous `$T` frame (phone.py
   `_prev_raw`). At 30 Hz they are usually the same frame; follow the code.
4. **Depth points use the capture pose; ultrasonic points use the current pose.** Depth confidence
   is `min(|v| / speed_ref, 1)`, then `*2-1` in the builder.
5. **Goal while tracking is lost:** computed from the last *tracked* pose, so it holds. The memory
   ring is cleared and nothing is stored while not tracking. The speed estimate holds its last value.
6. **No goal:** range `+inf`, which normalizes to `[1, 0, 1]`, plus the clock. The app never
   drives AUTO without a goal (section 7.7), but the observation is still built.
7. **Stack start:** on `start`, all four frames are the first frame and `sent` is zero.
8. **Bucket order:** bucket 0 is the rightmost (most negative bearing). Sector 0 is straight ahead,
   counter-clockwise. Steering positive is left. `$C` steer = `steer × max_steer_deg`.
9. **3-sensor builds** pad the fourth slot with 4.0, after left/right/back. No model uses this yet.
10. **`seq`** increments per `$C` and wraps at 65536.

### 6.2 Splitting `act` for modes

phone.py's `act` runs the policy, shields, and records `sent`. The app needs the policy's answer
every step (to show "what the model would do") but sends it only in AUTO. Split into:

- `observe(...)` → `obs` (unchanged from phone.py).
- `proposal(obs)` → raw action, plus the shielded command, **without** advancing `Unstick`
  (a pure computation, for display).
- `actAuto(obs)` → the shielded command with `Unstick` advanced (exactly phone.py's `act`).
- `commit(steerFrac, throttle)` → records what was really sent as next step's last commands,
  and returns the `$C` frame.

In AUTO, `actAuto` then `commit` must reproduce phone.py's `act` byte for byte; the golden tests
run that path. `Unstick` is reset on every entry into AUTO.

### 6.3 Tests in `core`

- Protocol: the two example frames of `docs/protocol.md` byte for byte, CRC-8/ATM check value,
  corrupted, short and wrong-type frames rejected (port `tests/test_protocol.py`).
- Memory ring: the worked example table in `docs/memory-ring.md`.
- Shield: port the cases of `tests/test_shield.py`.
- Golden replay: every step's `obs` within 1e-5, `cline` byte-exact, `shield_did` equal. With the
  ONNX Runtime JVM artifact, `action_raw` within 1e-5. Report the count of mismatching steps
  per input group, as phone_check does. Expect zero.

## 7. The Android app

### 7.1 Threads

| Thread | Does | Publishes |
|---|---|---|
| GL (GLSurfaceView renderer) | `session.update()`, draws the camera preview, records pose history, hands depth and camera images to workers | `PoseSnapshot` (pose, tracking, timestamp), pose history ring (last 1 s, keyed by frame timestamp) |
| Depth worker | depth image → buckets (7.4) | `DepthSnapshot` (ranges, fresh, stamp, capture pose) |
| Video worker | camera image → H.264 and/or JPEG (7.10) | frames to uplink and local server |
| Serial reader | USB lines → `$T` decode, invalid frames dropped silently | latest `Telemetry` + receive time |
| Main/UI | gamepad events, HUD, settings | `ManualInput` (steer, throttle, time) |
| **Control** | 30 Hz step (7.6), the only `$C` writer | `ControlState` for HUD, uplink, log |
| Network (coroutines) | uplink sockets, local Ktor server | inbound commands → a queue the control thread drains |

Snapshots are immutable objects swapped through `AtomicReference`. The control thread runs on
absolute deadlines (`deadline += 33_333_333 ns`; `LockSupport.parkNanos` until it); after an
overrun it skips to the next deadline instead of bursting. Raise its priority with
`Process.setThreadPriority(THREAD_PRIORITY_DISPLAY)`.

### 7.2 ARCore setup

- Check `ArCoreApk.getInstance().requestInstall` and the camera permission at start.
- `CameraConfigFilter`: target 30 fps, `DepthSensorUsage.DO_NOT_USE` (the S21 FE has no ToF).
  Among the matches, pick the CPU image size closest to 1280×720, else 640×480. Log the choice.
- `Config`: `depthMode = AUTOMATIC` (check `isDepthModeSupported` first), `focusMode = FIXED`,
  `updateMode = LATEST_CAMERA_IMAGE`, plane finding, light estimation and instant placement
  all off.
- Use `frame.camera.pose` (the physical camera), never `displayOrientedPose`.
- The activity is landscape-locked and keeps the screen on. On `onPause` the session pauses,
  and the control loop goes to STOPPED (7.7). It then stops sending `$C` on teardown, and the
  ESP32's failsafe takes over.

### 7.3 Pose and clocks

- Floor pose: `x = tx - mount·cosθ`, `y = -tz - mount·sinθ`, with `θ = atan2(-fz, fx)` and
  `fx = -2(qx·qz + qw·qy)`, `fz = -(1 - 2(qx² + qy²))` (phone.py `floor_pose`). `mount` is the
  bundle's `depth.mount_forward` (placeholder 0.18 m, until measured).
- **One clock:** the control loop's `now` is `SystemClock.elapsedRealtimeNanos()` in seconds.
  ARCore frame and depth timestamps are camera sensor timestamps. On most phones they share
  that time base. At startup, log `elapsedRealtimeNanos() - frame.timestamp` for 100 frames. If
  it is a steady 0-50 ms, use timestamps directly; otherwise subtract the measured offset.
  The memory ring's ages depend on this.
- Pose history: keep `(timestamp, pose)` for the last 1 s. The depth worker looks up the pose
  whose timestamp equals the depth image's, or the nearest one.

### 7.4 Depth image → 8 buckets (new design)

Input: `frame.acquireRawDepthImage16Bits()` (uint16 millimetres, 0 = no depth) and
`frame.acquireRawDepthConfidenceImage()` (uint8). Raw depth, not the smoothed
`acquireDepthImage16Bits`, because it reports invalid pixels honestly, and the simulator models
exactly that (dropout, and `stationary_dropout` when the car stops). A raw image whose timestamp
equals the previous one is not new. Copy both buffers and close the images on the GL thread;
do the rest on the depth worker.

Per new image, with the capture pose `P` (camera pose at the image's timestamp) and intrinsics
from `frame.camera.imageIntrinsics`, scaled from the CPU image size to the depth image size:

```
for each pixel (u, v) with depth z > 0 and confidence ≥ CONF_MIN:
    camera-frame point (ARCore camera: +X right, +Y up, looks along -Z):
        p = ((u - cx)/fx · z,  -(v - cy)/fy · z,  -z)
    world point w = P.transformPoint(p)                 // ARCore world, +Y up
    height above floor  h = w.y - (P.ty - CAM_HEIGHT)
    keep only H_MIN(r) ≤ h ≤ H_MAX                      // drop floor and overhead
    floor-plane offset from the camera:  dx = w.x - P.tx,  dy = -(w.z - P.tz)
    r = hypot(dx, dy);  bearing = wrap(atan2(dy, dx) - θ_P)   // θ_P: heading of P
    bucket k = floor((bearing + FOV/2) / (FOV/8)), keep 0 ≤ k ≤ 7
per bucket:
    if count ≥ MIN_PIXELS: value = clip(percentile(r, Q), min_range, max_range); fresh = true
    else:                  value = previous value of this bucket (held);       fresh = false
```

- `FOV` is the bundle's 69°, regardless of the real lens. If the real field of view is narrower,
  the outer buckets simply see fewer pixels. Log the real horizontal FOV from the intrinsics.
- Ranges are measured from the camera, as the simulator's rays are (memory points are placed at
  `mount_forward + d·cos a`). Initial held values are `max_range`, as in the simulator.
- Starting values for the tunables, to be set on the bench: `CONF_MIN` 128 (of 255),
  `MIN_PIXELS` 5, `Q` the 5th percentile, `H_MAX` 0.40 m, and `H_MIN(r) = 0.04 + 0.03·r` m.
  `H_MIN` grows with range because depth noise grows with range, and a fixed 4 cm would turn
  far floor into phantom walls. `CAM_HEIGHT` is the measured lens height on the car, set in
  the app's settings.
- Precompute `(u - cx)/fx` and `(v - cy)/fy` per column and row when the resolution changes.
  About 15k pixels per image; this is a few hundred microseconds.
- The HUD and the log carry per-bucket pixel counts, so dropout can be measured against
  `depth.stationary_dropout` (`docs/sim2real.md`).
- Keep the depth stage behind an interface so the smoothed image, or a different statistic,
  can be swapped in after bench tests.

**Bench check before any AUTO driving:** a wall at 1.0, 2.0 and 3.0 m straight ahead and at
±25°, a box at 0.5 m, the floor alone (every bucket must read 5.0), and a chair (legs). Compare
against a tape measure, still and moving. Record results in `docs/sim2real.md`.

### 7.5 Serial transport

Interface `CarTransport { fun write(line: ByteArray); val lines: Flow<String>; val state }`.
Two implementations:

1. **`UsbSerialTransport`** (usb-serial-for-android). The BOM's ESP32-S3 DevKitC has native USB,
   so it shows up as CDC-ACM; the library also handles CP210x/CH340 boards. Use a
   `USB_DEVICE_ATTACHED` intent filter with a `device_filter.xml` so permission is granted on plug-in.
   115200 8N1. The reader assembles `\n`-terminated lines and decodes `$T`, dropping bad frames.
   A frame failing CRC is counted for the HUD, never acted on.
2. **`SimEsp32Transport`**, in-app, for bench work without a car. It acts as a kinematic echo:
   speed follows `throttle × 1.5` (or `× 0.6` reversing) with τ = 0.25 s, steering follows the
   command at 200°/s, ultrasonics `-1.000`, flags `NO_ENCODER` optional, and the 200 ms
   failsafe is implemented. Selected in settings. It lets modes, gamepad, web control and video
   be built and tested before the ESP32 firmware exists.

`$T` age is shown on the HUD. With no `$T` for 500 ms, the HUD shows "ESP32 silent". The
control loop still sends `$C`, since that is the ESP32's heartbeat.

### 7.6 One control step (30 Hz)

```
snap = latest Telemetry, DepthSnapshot, PoseSnapshot, goals, manual input, inbound commands
if not started and tracking:               controller.observe(..., start = true); started = true
else if started:                           obs = controller.observe(..., start = false)
proposal = controller.proposal(obs)        // what the model would do, for display
arbiter.update(inbound commands, gamepad, watchdogs, tracking, arrival, thermal)
cmd = when (arbiter.mode) {
    AUTO    -> controller.actAuto(obs)
    MANUAL  -> manual.command() then the shield without back-out, if "assist" is on (default on)
    STOPPED -> brake(): throttle = -brake·sign(v) while |v| > 0.1 m/s, else 0; steer 0
}
frame = controller.commit(cmd)            // records sent, builds $C
transport.write(frame); log(step record); publish ControlState
```

Until ARCore first tracks, the loop sends STOPPED `$C` frames and builds no observation. After a
session pause/resume or a tracking gap over 5 s, it restarts with `start = true`.

Arrival: in AUTO, when the phone's own range to the current goal is ≤ `goal.radius` (0.5 m),
pop the goal and move to the next one. With no goal left, go to STOPPED and emit an `arrived` event.

### 7.7 Modes and arbitration

Three modes: **STOPPED** (the default at launch, and the e-stop), **MANUAL**, **AUTO**.

| From | Event | To |
|---|---|---|
| any | e-stop: DS4 Circle, web STOP (any logged-in user), on-screen STOP | STOPPED |
| STOPPED | DS4 Cross, with triggers released | MANUAL (gamepad) |
| STOPPED, MANUAL | DS4 Triangle, or web "Auto" from the driver | AUTO, only if tracking, a goal is queued, the ESP32 link is up and the supervision rule holds; otherwise refused with a reason |
| STOPPED | web "Manual" from the driver | MANUAL (web) |
| AUTO | DS4 stick or trigger past 0.3 | MANUAL (gamepad): the human takes over at once |
| AUTO | queue empty after arrival | STOPPED |
| AUTO | tracking lost for more than 1.0 s | STOPPED (the model trained on 0.5 s outages and keeps driving through those) |
| AUTO | supervision lost (below) | STOPPED |
| MANUAL (web) | no `drive` message for 250 ms | throttle 0, mode kept |
| MANUAL (web) | no `drive` message for 2 s | STOPPED |
| MANUAL (gamepad) | gamepad disconnected | STOPPED |
| any | thermal status CRITICAL, or ESP32 link lost | STOPPED |

**Supervision rule for AUTO** (a setting, this is the default): AUTO continues while the DS4 is
connected to the phone **or** the web driver's socket has delivered a heartbeat within 1 s.
With neither, nobody can stop the car except by catching it.

**Web driver lease:** one web user at a time holds control ("Take control"; the holder sees
"Release"). Any logged-in user can press STOP. The gamepad outranks the web lease: while the DS4
is the MANUAL source, web `drive` and mode messages are ignored, apart from STOP.

The arbiter is a pure class in `core/control` with a fake clock. Every row of this table is a
unit test.

### 7.8 DualShock 4

Pairing: hold Share + PS until the light bar flashes, then pair from Android's Bluetooth settings.
Android maps the DS4 as a standard gamepad. Expected mapping, which **must be verified** on the
phone with a raw-input debug screen in the app (older layouts swap Cross and Circle):

| Control | Android | Use |
|---|---|---|
| left stick X | `AXIS_X` | steering: `steer = -x` (stick right is a right turn, which is negative) |
| R2 | `AXIS_RTRIGGER` (or `AXIS_GAS`) | forward throttle |
| L2 | `AXIS_LTRIGGER` (or `AXIS_BRAKE`) | reverse / brake; throttle = R2 − L2 |
| Cross | `BUTTON_A` | MANUAL |
| Circle | `BUTTON_B` | STOP |
| Triangle | `BUTTON_Y` | AUTO |
| R1 | `BUTTON_R1` | drop a goal 4 m straight ahead (demo without a laptop) |
| L1 | `BUTTON_L1` | clear the goal queue |
| Options | `BUTTON_START` | toggle shield assist in MANUAL |

Deadzone 0.08 on the stick, 0.05 on the triggers. A "max manual throttle" setting (default 0.6)
scales manual throttle for first drives. Events arrive through the activity's
`onGenericMotionEvent` and `dispatchKeyEvent`. Only the latest value matters, so store it with
its time.

### 7.9 Goals

A goal is a point in ARCore world coordinates, stored once as numbers, **not** as an ARCore
Anchor. Anchors move when ARCore corrects its map, which is a relocalization jump, and the
model never trained on those. Keep it in the pin's frame, as `docs/goal-block.md` says.

Ways to set one:

1. **Tap on the video** (web, driver only). The browser sends the normalized `(u, v)` and the
   timestamp of the frame it was showing. The phone takes the pose and intrinsics of that frame
   from a history kept per encoded frame, casts the ray, and intersects it with the floor plane
   `y = P.ty - CAM_HEIGHT`. A ray that misses, or lands more than 15 m away, is refused.
2. **DS4 R1**: 4 m ahead of the car along its heading.
3. **Mini-map click** (web): a floor point relative to the car's current pose.

Queue rules: training goals are 2-12 m away along the path. A tap more than 10 m away is split
into waypoints at most 8 m apart along the straight line, and the UI says so. A goal under 0.5 m
away counts as arrived at once, so goals under 1 m are refused. Show a warning when a goal lands
within 0.5 m of a remembered obstacle point, since training goals keep that clearance.

The phone reports every goal's floor position and its projection into the current image, so
the browser draws markers without knowing any camera math.

### 7.10 Video

Source: `frame.acquireCameraImage()` (YUV_420_888, the CPU image chosen in 7.2) on the GL thread.
Copy it into the encoder's input image right away and close it. ARCore holds only a few images.

- **H.264:** `MediaCodec` `video/avc`, Baseline profile (no B-frames), 15 fps (every other
  camera frame), 1.2 Mbit/s VBR, keyframe every 1 s, input from `getInputImage()`. Send the
  codec-config buffer (SPS/PPS) before every keyframe so any viewer can start at any keyframe.
  Bitrate and fps are changeable at runtime (`setParameters`). Request a keyframe on demand
  (`PARAMETER_KEY_REQUEST_SYNC_FRAME`).
- **JPEG:** `YuvImage.compressToJpeg` at 640×360, quality 60, 10 fps. Produced only while some
  subscriber wants JPEG (offline viewers, or a browser without WebCodecs).
- Each encoded frame is remembered for 2 s with its capture timestamp, pose and intrinsics, for
  tap-to-goal.
- Overlays are **not** drawn into the video. They travel as state messages, and the browser draws
  them, so the encoder stays simple and the picture stays clean.
- The phone may be mounted either way round in landscape. A setting rotates the video by 180°
  for viewers (`rotate180` in the state message). The pose math is unaffected.

Binary video message (one WebSocket binary frame):

```
byte 0     kind: 1 = H.264 config (SPS/PPS), 2 = H.264 keyframe, 3 = H.264 delta, 4 = JPEG
bytes 1-8  capture timestamp, microseconds, big-endian int64 (the key for tap-to-goal)
bytes 9-   payload: Annex-B NAL units, or a JPEG file
```

In the browser, `VideoDecoder.configure({codec, optimizeForLatency: true})` with no
`description`, so it takes Annex-B. Build the `avc1.PPCCLL` codec string from bytes 1-3 of the
SPS. Feed `EncodedVideoChunk({type, timestamp, data})` and draw to a canvas.

### 7.11 Uplink and the local server

**Uplink:** two WebSockets to the hub, `wss://car.dylantamayo.dev/ws/car` (control and state)
and `/ws/car/video`, both with `Authorization: Bearer <CAR_TOKEN>`. Two sockets, so a burst of
video never queues ahead of a STOP going the other way or of state messages. Reconnect with
backoff (1, 2, 4, 8, max 10 s), and ping every 15 s (the tunnel closes idle sockets). Watch
the video socket's send queue. Past 500 KB, drop delta frames until the next keyframe and halve
the bitrate; recover slowly. The uplink works over venue Wi-Fi or cellular; at 1.2 Mbit/s the
video is about 9 MB a minute.

**Local server:** Ktor CIO on port 8080, always running. It serves `web/` from assets and the
same API as the hub (section 8), with the phone itself as the car. Offline use: a laptop joins
the phone's hotspot (or any shared network) and opens `http://<phone-ip>:8080`. The phone's
screen shows that URL and a QR code. Login uses accounts the hub syncs to the phone, plus a
local PIN set on the phone for when the hub has never been reached. Plain HTTP means no
WebCodecs (it needs a secure context), so local viewers get JPEG, and no browser Gamepad API
(the DS4 on the phone covers that). Both endpoints can be live at once: local and remote
commands go through the same arbiter and the same single web lease.

A "webhook" is not used. The phone is not reachable from the internet; it always dials out.

### 7.12 On-phone UI

Full-screen camera preview with a HUD: mode (large), control source, tracking state, ESP32 link
(`$T` age, flags decoded: FAILSAFE, NO_ENCODER, LOW_BATTERY, US_TIMEOUT, OVERCURRENT), hub link,
local URL + QR, gamepad, depth buckets as a fan with per-bucket pixel counts, speed, sent command
next to the model's proposal, shield state, goal range, loop timing (step period, jitter,
inference ms), thermal status and battery. A large STOP button. A settings screen holds the
transport choice, hub URL and car token, `max_steer_deg` (must equal the ESP32's), `CAM_HEIGHT`,
mount offset override, depth tunables, max manual throttle, supervision rule, model bundle
choice, and video settings. Settings persist in DataStore. Enable screen pinning for demos so a
stray swipe cannot leave the app.

### 7.13 Logging

Every control step appends one record to a session log in app storage (gzipped JSON lines):
the 5.2 golden `in` and `out` fields, plus mode, source, arbiter events, depth pixel counts, step
timing and inference time. That is about 1 KB a step, under 2 MB a minute compressed. Logs are
listed and downloadable from the web app (driver only), or with `adb pull`. They feed
`phone_replay` (5.3) and every sim2real measurement.

### 7.14 Heat and power

ARCore, depth, encoding, inference and two radios all run on a phone on a car. Listen to
`PowerManager.addThermalStatusListener`. At MODERATE, drop video to 10 fps; at SEVERE, drop to
JPEG at 2 fps or no video; at CRITICAL, go to STOPPED. Measure a 10-minute AUTO session's
temperature and battery drain early (milestone M5). The phone also powers the ESP32 over OTG
unless the hardware team adds a powered OTG adapter; that is their call, but they should know
the drain.

## 8. carlink v1: phone ↔ hub ↔ browser

JSON text frames, every message `{"v":1, "type": ..., ...}`. Video uses the binary framing of
7.10. The same messages pass over the local server, so the browser cannot tell which it reached.

**Phone → browsers** (through the hub, or direct):

| type | rate | content |
|---|---|---|
| `hello` | on connect | car id, app version, model name, obs size, video sizes, `rotate180` |
| `state` | 10 Hz | `t` (phone ms), mode, source, driver (user name or null), tracking, `v`, steer measured, `sent` {steer, throttle}, `proposal` {steer, throttle}, shield (passed/capped/braked/backing), `us` [4], `depth` [8], `depth_fresh` [8], goal range and bearing, patience s, goals [{id, x, y, u, v}], esp32 {age_ms, flags}, loop {period_ms, jitter_ms, infer_ms}, thermal, battery |
| `map` | 2 Hz | pose {x, y, θ}, trail (last 200 poses), memory points (≤ 500, floor frame), goals |
| `event` | as they happen | `arrived`, `estop` (by whom), `mode` (from, to, why), `refused` (what, why), `tracking_lost`, `failsafe` |

**Browser → phone** (the hub forwards only what the sender may send, and adds `user`):

| type | who | content |
|---|---|---|
| `stop` | any logged-in user | — |
| `lease` | logged-in | `{take: true \| false}` |
| `mode` | driver | `{want: "AUTO" \| "MANUAL" \| "STOPPED"}` |
| `drive` | driver | `{seq, steer, throttle}` at 30 Hz while web-driving; doubles as heartbeat |
| `heartbeat` | driver | 2 Hz while holding the lease and not driving |
| `goal` | driver | `{tap: {u, v, frame_t}}` or `{floor: {dx, dy}}` (car-relative) |
| `goals_clear` | driver | — |
| `assist` | driver | `{shield: bool}` |
| `video` | anyone | `{format: "h264" \| "jpeg"}` subscription |
| `public` | driver | `{viewing: bool}`: whether logged-out visitors see video |

The phone enforces the lease and the mode rules itself. The hub authenticates and tags messages,
but the phone is the authority, because the local server has no hub in front of it.

## 9. Hub server

Kotlin, Ktor, in `car/server`, using `car/hub`. Docker image (multi-stage Gradle build, JRE 17
runtime), added to `/home/dylan/my-server/dylantamayo/docker-compose.yml` as service `carhub` on
the `tunnel` network, with the build context pointing at this repo (as `sponsorpage` does).

Endpoints:

| Path | Who | Does |
|---|---|---|
| `GET /`, `/static/*` | public | the web app |
| `POST /api/login`, `POST /api/logout`, `GET /api/me` | public | session cookie (signed, `HttpOnly`, `Secure`, `SameSite=Lax`) |
| `GET /api/logs` | logged-in | the phone's session logs (proxied over the control socket) |
| `WS /ws/view` | public | state, map and events for everyone; video if public viewing is on or the user is logged in; control messages only from logged-in users |
| `WS /ws/car`, `WS /ws/car/video` | the phone (`CAR_TOKEN`) | the car's side |

- Users: a mounted file of usernames with bcrypt hashes, and `java -jar server.jar adduser <name>`
  to add one. Secrets (`SESSION_KEY`, `CAR_TOKEN`) come from the compose `.env`, never the repo.
  Rate-limit logins per IP. The hub pushes the user list (hashes only) to the phone on connect,
  for offline login.
- Fan-out: each viewer has a bounded send queue. A viewer that falls behind skips delta frames
  until the next keyframe, and a new viewer starts at the next keyframe (at most 1 s). Cap
  viewers at 50. Home upload bandwidth is the real limit: about 1.2 Mbit/s per H.264 viewer.
- One car, `car1`, but messages carry the id so a second car is not a rewrite.
- No state is stored except users. Restarting the hub drops sockets, which reconnect.

## 10. Web app

Static, in `car/web/`: `index.html`, ES modules, one stylesheet, no framework and no build step.

- **Everyone:** the live video with overlays (goal markers at their `u, v`; a steering bar
  showing the sent command beside the model's proposal; a shield badge), a depth fan and memory
  radar, the mini-map with trail and goals, mode badge, speed, connection quality, goals reached.
  The video is H.264 through WebCodecs, falling back to JPEG.
- **Logged in:** a STOP button that is always visible, "Take control" for the lease, and as
  driver: Manual / Auto / Stop, an on-screen joystick (pointer events, works on phones), a
  laptop gamepad through the browser Gamepad API (HTTPS only), tap the video to queue a goal,
  click the map to queue a goal, clear goals, shield assist toggle, public viewing toggle, and
  session log downloads.
- Latency readout: the browser pings the phone, and shows round-trip time and video age (frame
  capture time against the phone clock, offset estimated from the pings).
- Same files served by the hub and the phone. The page detects HTTP vs HTTPS and subscribes to
  JPEG or H.264 accordingly.

## 11. Safety layers

| # | Layer | Catches |
|---|---|---|
| 1 | ESP32 200 ms failsafe (protocol v1) | app crash, phone locked, USB unplugged |
| 2 | Control thread owns `$C`; STOPPED brakes actively | stalls elsewhere in the app |
| 3 | AUTO stops after 1 s of lost tracking | ARCore failure |
| 4 | Web manual: 250 ms → throttle 0, 2 s → STOPPED | network loss while driving remotely |
| 5 | AUTO supervision rule | nobody watching |
| 6 | Speed shield + back-out in AUTO; shield on by default in MANUAL | the model's own crashes; human error |
| 7 | E-stop from DS4, web, phone screen | anything else |
| 8 | Thermal CRITICAL → STOPPED | overheating |
| 9 | Max manual throttle setting | first drives |

## 12. Testing and verification

| Level | What | Where |
|---|---|---|
| Unit | codec, memory example, shield, patience, floor pose, arbiter table, bundle loading, `$C` formatting edge cases | `car/core` JVM tests |
| Port | golden replay, `obs`/`$C`/action, zero mismatches expected | `car/core` |
| Depth | synthetic depth images (flat floor → all 5.0; wall at known distance and angle; one box) through the bucketizer | `car/android` JVM tests (keep the bucketizer free of Android types) |
| Hub | auth gates (a viewer cannot drive; non-driver commands dropped; car token required), lease, fan-out back-pressure | Ktor `testApplication` |
| Device | `phone_replay` on real session logs | Python |
| Bench | phone in hand, `SimEsp32Transport`: modes, DS4, web control, video, tap-to-goal, latencies | manual checklist in `docs/phone-app-bench.md` |
| Car | depth vs tape measure; `max_steer_deg`; speed estimate vs stopwatch; `$C` → wheel latency; 10-minute thermal run; first AUTO in a taped arena with the DS4 in hand | `docs/sim2real.md` |

Run `./gradlew check` and `pytest` before every commit that touches either side.

## 13. Milestones

Dates assume the midterm demo is about 2026-10-15 (memory: "mid-Oct") and the final is the
first week of December. Bench and car steps need the user (and later the car) in the loop.

| # | Target | Done when |
|---|---|---|
| M0 | Oct 2-4 | SDK installed; `car/` skeleton builds; empty app installs on the S21 FE over wireless adb; bundle exporter and golden dump committed with tests |
| M1 | Oct 4-7 | `core` port complete; golden replay passes with zero mismatches; ONNX JVM test passes |
| M2 | Oct 6-9 | On the phone: ARCore pose, depth buckets on the HUD, step logs; `phone_replay` passes on a hand-carried log; first depth bench numbers |
| M3 | Oct 8-11 | `SimEsp32Transport` and USB transport; DS4 driving in MANUAL; arbiter with all watchdogs; model proposal shown live |
| M4 | Oct 10-14 | Hub deployed at `car.dylantamayo.dev`; web app with video (H.264 + JPEG), overlays, login, lease, web driving; local server offline mode tested on the hotspot |
| **Midterm** | ~Oct 15 | **Demo floor:** live public stream with overlays, DS4 driving, the model's proposal drawn live beside the human's command. AUTO only if the chassis and ESP32 are ready and M5's bench checks pass |
| M5 | Oct 15-31 | Goals (tap, R1, map), AUTO end to end; on-car measurements; first AUTO runs in a taped arena; thermal run |
| M6 | Nov | Hardening from logs, depth tuning, showcase polish, docs (`README`, `CLAUDE.md`, the bench checklist) |
| Final | Dec 1-5 | Rehearsed demo, online and offline |

## 14. What others must supply

- **ESP32 firmware (teammates):** protocol v1 exactly, `$T` at 30 Hz, the 200 ms failsafe with a
  throttle ramp on recovery, `NO_ENCODER` set honestly, and the same `MAX_STEER_DEG` as the
  app's setting. The `SimEsp32Transport` lets the app proceed without it.
- **Chassis measurements** (`docs/sim2real.md`): full-lock steering angle, camera mount offset
  ahead of the car's reference point, camera height, real top speeds forward and reverse.
- **The user:** wireless-adb pairing, the `car.dylantamayo.dev` public hostname in Cloudflare,
  the hub's `.env` secrets, a DS4 charged, and accounts for whoever may drive.

## 15. Risks

| Risk | Effect | Mitigation |
|---|---|---|
| Real depth differs from the simulator's model (dropout, noise, flying pixels) | the model sees a different world | 7.4 bench tests; per-bucket counts logged; tunables; the shield does not depend on the model |
| ARCore depth is poor when stationary, as the simulator assumes | the first metres of a drive start blind | the ultrasonics and the shield cover the front; wheel the car 1 m before AUTO, or accept it, since the model trained on it |
| ARCore relocalization jumps | a brief swerve (`docs/goal-block.md`) | goals are raw coordinates, not anchors; AUTO tracking timeout |
| Phone heat or battery under full load | throttling, then a stopped demo | 7.14 policy; measure in M5 |
| Venue Wi-Fi blocks devices from each other, or needs a captive portal | offline mode cannot reach the laptop | the phone's own hotspot; uplink over cellular |
| Home upload bandwidth with many viewers | stutter for everyone | per-viewer skipping, viewer cap, bitrate adapts |
| The team moves compute to a depth camera + SBC (`docs/architecture.md`, `hardware-bom.md` option A) | the Android app's policy half is replaced | `core` is plain JVM; carlink v1, the hub and the web app do not care what the car runs on, and a Python car client could speak carlink v1 |
| DS4 mapping differs from the table | wrong buttons | raw-input screen; mapping stored in settings |
| Timestamp bases differ between camera and system clock | memory ages wrong | measured at startup (7.3) |

## 16. Open questions (defaults chosen; change any of them)

1. AUTO supervision rule: DS4 connected **or** web driver heartbeat (7.7). Stricter alternative:
   hold L1 as a dead-man switch during AUTO.
2. Hostname: `car.dylantamayo.dev`.
3. Midterm scope: the demo floor in section 13, with AUTO only if the car is ready.
