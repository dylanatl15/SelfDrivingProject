"""Record the phone controller's inputs and outputs, step by step, for the Kotlin port to replay.

    python -m selfdrive.link.golden --onnx M.onnx --env E.yaml --seeds 4000000 4000001 \\
        --steps 400 --out golden.jsonl.gz

One JSON line per control step: everything `PhoneController.observe` was handed (the `$T` line,
the depth image, both poses, the pin, the clock) and what came out (the observation, the raw
policy action, the `$C` frame). The simulator drives (the `shadow` loop of `phone_check`), so
the inputs are the ones a real run would produce. A header line carries the config bundle.
The port must reproduce every observation within 1e-5 and every frame byte for byte.
"""

from __future__ import annotations

import argparse
import copy
import gzip
import json
import math

from ..config import load_env_config
from ..envs.car_env import CarEnv
from ..export.bundle import build
from .phone import OnnxPolicy, PhoneController
from .phone_check import SimPhone
from .protocol import decode_telemetry
from .sim_link import SimEsp32


def _pose(p) -> list:
    return [p.tx, p.ty, p.tz, p.qx, p.qy, p.qz, p.qw, p.tracking]


def record(cfg, policy, seeds, steps, max_steer_deg: float | None = None):
    env_cfg = copy.deepcopy(cfg)
    env = CarEnv(env_cfg)
    phone = PhoneController(cfg, policy)
    if max_steer_deg is not None:
        phone.max_steer_deg = max_steer_deg
    for seed in seeds:
        obs, _ = env.reset(seed=seed)
        sim, link = SimPhone(env), SimEsp32(env, has_encoder=True)
        sim.reset()
        start = True
        for _ in range(steps):
            line = link.readline()
            image, pose, pin = sim.image(), sim.pose(), sim.pin()
            mine = phone.observe(decode_telemetry(line), image, pose, pin, sim.now, env.dt, start)
            frame = phone.act(mine)
            yield {
                "seed": seed, "start": start, "now": sim.now, "dt": env.dt,
                "telemetry": line.decode().strip() if isinstance(line, bytes) else line.strip(),
                "ranges": [float(v) for v in image.ranges],
                "fresh": [bool(v) for v in image.fresh], "fov": image.fov, "stamp": image.stamp,
                "image_pose": _pose(image.pose), "pose": _pose(pose),
                "pin": None if pin is None else list(pin),
                "obs": [float(v) for v in mine],
                "did": int(phone.did),
                "frame": frame.decode().strip() if isinstance(frame, bytes) else frame.strip(),
            }
            start = False
            link.write(frame)
            obs, _, terminated, truncated, _ = env.step(policy(obs))
            sim.advance()
            if terminated or truncated:
                break


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--onnx", required=True)
    p.add_argument("--env", required=True)
    p.add_argument("--seeds", type=int, nargs="+", required=True)
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    cfg = load_env_config(args.env)
    cfg.goal.arrival_from_odometry = True
    policy = OnnxPolicy(args.onnx)
    with gzip.GzipFile(args.out, "wb", mtime=0) as fh:
        head = build(cfg, "")
        head["max_steer_deg"] = math.degrees(cfg.car.max_steer_rad)
        fh.write((json.dumps({"bundle": head}) + "\n").encode())
        for row in record(cfg, policy, args.seeds, args.steps):
            fh.write((json.dumps(row) + "\n").encode())


if __name__ == "__main__":
    main()
