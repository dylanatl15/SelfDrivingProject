"""Replay a step log from the phone through the Python controller and report where they differ.

    python -m selfdrive.link.phone_replay steps-1700000000000.jsonl.gz --env configs/env_waypoint_s2_patience.yaml

The phone writes one line per control step (plan 7.13) in the fields of `selfdrive.link.golden`
plus its mode, sender and timings. Each step's inputs go through `PhoneController.observe`; the
observation must match the Kotlin one within 1e-5. In AUTO steps the logged policy action is fed
through `act`, and the `$C` frame must match byte for byte. Steps in other modes carry no policy
action: the commands the phone sent are installed as the controller's last commands instead.
Exit status 1 when anything differs.
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys

import numpy as np

from ..config import load_env_config
from .phone import ArPose, DepthImage, PhoneController
from .protocol import Telemetry

TOL = 1e-5


def _pose(p) -> ArPose:
    return ArPose(*[float(v) for v in p[:7]], bool(p[7]))


def read(path: str):
    with gzip.open(path, "rt") as fh:
        head = json.loads(fh.readline())
        rows = []
        try:
            for line in fh:
                rows.append(json.loads(line))
        except (EOFError, json.JSONDecodeError):
            pass  # the app was still writing, or was killed mid-line
    return head, rows


def replay(cfg, rows, tol: float = TOL):
    """Yield (step, row, obs diff, frame match or None, Python's frame or None) for each logged step."""
    action = np.zeros(2, dtype=np.float32)
    phone = PhoneController(cfg, lambda obs: action)
    for i, r in enumerate(rows):
        image = DepthImage(np.array(r["ranges"]), np.array(r["fresh"], dtype=bool), r["fov"],
                           r["stamp"], _pose(r["image_pose"]))
        pin = None if r["pin"] is None else tuple(r["pin"])
        t = r["telemetry"]
        mine = phone.observe(Telemetry(int(t[0]), *[float(v) for v in t[1:7]], int(t[7])),
                             image, _pose(r["pose"]), pin, r["now"], r["dt"], r["start"])
        diff = float(np.max(np.abs(mine - np.array(r["obs"], dtype=np.float32))))
        match = mine_frame = None
        # Steps without an observation still send frames, so follow the phone's sequence number.
        phone.seq = int(r["frame"].split(",")[1])
        if r.get("action") is not None:  # AUTO: the policy ran
            action = np.array(r["action"], dtype=np.float32)
            frame = phone.act(mine)
            frame = frame.decode() if isinstance(frame, bytes) else frame
            mine_frame = frame.strip()
            match = mine_frame == r["frame"]
        else:
            phone.sent = np.array([r["steer"], r["throttle"]])
            phone.did = int(r["did"])
        yield i, r, diff, match, mine_frame


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("log")
    p.add_argument("--env", required=True, help="the env YAML the model was trained with")
    p.add_argument("--show", type=int, default=10, help="how many differing steps to list")
    args = p.parse_args(argv)
    cfg = load_env_config(args.env)
    cfg.goal.arrival_from_odometry = True
    head, rows = read(args.log)
    # The log's bundle is what the phone ran; the YAML only has to describe the same observation.
    for k, v in head.get("bundle", {}).get("shield", {}).items():
        if hasattr(cfg.shield, k):
            setattr(cfg.shield, k, v)
    if not rows:
        print("no steps in the log")
        return 1
    steps = auto = obs_bad = frame_bad = 0
    worst = 0.0
    shown = 0
    modes: dict[str, int] = {}
    for i, r, diff, match, py in replay(cfg, rows):
        steps += 1
        modes[r["mode"]] = modes.get(r["mode"], 0) + 1
        worst = max(worst, diff)
        bad_obs = diff > TOL
        bad_frame = match is False
        auto += match is not None
        obs_bad += bad_obs
        frame_bad += bad_frame
        if (bad_obs or bad_frame) and shown < args.show:
            shown += 1
            print(f"step {i} t={r['now']:.2f} mode={r['mode']}: obs diff {diff:.2e}"
                  + (f", phone sent {r['frame']}, Python {py}" if bad_frame else ""))
    print(f"{steps} steps ({', '.join(f'{k} {v}' for k, v in sorted(modes.items()))}), "
          f"{auto} with a policy action")
    print(f"observations off by more than {TOL:g}: {obs_bad} (largest {worst:.2e})")
    print(f"frames not reproduced: {frame_bad} of {auto}")
    return 1 if obs_bad or frame_bad else 0


if __name__ == "__main__":
    sys.exit(main())
