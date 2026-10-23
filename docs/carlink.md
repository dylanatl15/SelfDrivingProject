# carlink v1

JSON text frames `{"v":1,"type":...}` between the phone, the hub and browsers, plus a binary
video framing. Plan section 8 is the design; this is the field-level contract the web app
(`car/web`) and the hub (`car/server`) are written against. The phone is the authority on modes
and the driving lease; the hub only authenticates, tags `user`, and filters with `Carlink.vet`.

## Phone -> browsers

- `hello`: `car`, `app`, `model`, `obs`, `rotate180`.
- `state` (10 Hz): `t` (phone ms since epoch), `mode` (STOPPED/MANUAL/AUTO), `source`, `driver`
  (user or null), `tracking`, `v` (m/s), `sent` `{steer, throttle}` (fractions, steer positive
  left), `proposal` `{steer, throttle}`, `shield` (`passed|capped|braked|backing`), `assist`,
  `us` [4] metres (-1 = no echo), `depth` [8] metres (bucket 0 rightmost), `depth_fresh` [8] 0/1,
  `goal` `{range, bearing}`, `patience` s, `goals` [`{id, x, y, u, v}`] where `u`, `v` are
  0..1 in the video frame (null when behind the camera), `esp32` `{age_ms, flags[]}`, `loop`
  `{period_ms, jitter_ms, infer_ms}`, `thermal`, `battery`, `reached`.
- `map` (2 Hz): `pose` `{x, y, theta}`, `trail` [[x, y]], `points` [[x, y]], `goals` [`{id, x, y}`].
- `event`: `kind` = `arrived | estop (by) | mode (from, to, why) | refused (what, why) | tracking_lost | failsafe`.
- `public` `{viewing}` echoes the public-video flag so the hub can gate logged-out viewers.

## Hub -> phone

`video_want {h264, jpeg}` (what subscribers need), `keyframe` (request a sync frame),
`users {users: {name: bcrypt}}` for offline login. Browser messages arrive with `user` set.

## Browser -> phone

`stop`, `lease {take}`, `mode {want}`, `drive {seq, steer, throttle}` (30 Hz, also the heartbeat),
`heartbeat` (2 Hz while holding the lease and not driving), `goal {tap: {u, v, frame_t}}` (`frame_t`
is the video frame's capture time in microseconds) or `goal {floor: {dx, dy}}` (metres, car
relative, dx forward, dy left), `goals_clear`, `assist {shield}`, `video {format}`,
`public {viewing}`, `ping {n}` (answered by the hub with `pong {n, hub_ms}`). Hub-only extras:
`session {user, online, public}` on connect, `event car_offline`.

## Video (binary frame, `/ws/car/video` and `/ws/view`)

Byte 0 kind (1 H.264 SPS/PPS, 2 keyframe, 3 delta, 4 JPEG), bytes 1-8 capture time in
microseconds (big-endian int64), then the payload. The phone sends kind 1 before every keyframe;
browsers prepend it to the keyframe for WebCodecs (Annex-B, no `description`).
