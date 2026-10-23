"""Write the phone's model bundle: the ONNX policy beside one JSON file of every constant.

    python -m selfdrive.export.bundle --onnx runs/exports/<model>.onnx --env configs/<env>.yaml \\
        --out car/android/src/main/assets/models/<name>

writes `<name>.onnx` and `<name>.json`. The Kotlin app reads its observation layout, depth and
ultrasonic geometry, car limits, shield and goal rules from the JSON and nowhere else, so
there is no second copy of a constant to drift. It refuses a bundle whose `obs_size` disagrees
with the ONNX input, or whose `schema` it does not know.

Changing a key's name or meaning means a new `schema`.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
from pathlib import Path

from ..config import load_env_config
from ..envs.car_env import EnvConfig
from ..sensors.ultrasonic import UltrasonicArray

SCHEMA = 1


def build(cfg: EnvConfig, onnx_file: str, obs_size_onnx: int | None = None) -> dict:
    o, d, car, sh, g = cfg.obs, cfg.depth, cfg.car, cfg.shield, cfg.goal
    if obs_size_onnx is not None and obs_size_onnx != o.size:
        raise ValueError(f"the ONNX takes {obs_size_onnx} inputs but the env config builds "
                         f"{o.size}")
    us = UltrasonicArray(cfg.ultrasonic)
    return {
        "schema": SCHEMA,
        "onnx": onnx_file,
        "obs_size": o.size,
        "dt": cfg.dt,
        "obs": {
            "n_depth": o.n_depth, "n_ultrasonic": o.n_ultrasonic, "frame_stack": o.frame_stack,
            "per_frame": o.per_frame,
            "norm_depth_max": o.norm_depth_max, "norm_ultra_max": o.norm_ultra_max,
            "norm_speed_max": o.norm_speed_max, "norm_steer_max": o.norm_steer_max,
            "memory_sectors": o.memory_sectors, "memory_seconds": o.memory_seconds,
            "norm_memory_max": o.norm_memory_max,
            "goal_block": o.goal_block, "norm_goal_max": o.norm_goal_max,
            "goal_patience": o.goal_patience, "norm_patience_max": o.norm_patience_max,
            "patience_gain": o.patience_gain,
        },
        "depth": {
            "fov_rad": math.radians(d.fov_deg), "n_buckets": d.n_buckets,
            "max_range": d.max_range, "min_range": d.min_range,
            "mount_forward": d.mount_forward, "speed_ref": d.speed_ref,
        },
        "ultrasonic": {
            "names": list(us.names), "max_range": cfg.ultrasonic.max_range,
            "mounts": us.mounts.tolist(), "angles_rad": us.angles.tolist(),
        },
        "car": {
            "max_steer_rad": car.max_steer_rad, "max_speed_fwd": car.max_speed_fwd,
            "max_speed_rev": car.max_speed_rev,
        },
        "shield": {
            "enabled": sh.enabled, "margin": sh.margin, "horizon": sh.horizon,
            "floor": sh.floor, "brake": sh.brake, "slack": sh.slack,
            "unstick_after": sh.unstick_after, "unstick_for": sh.unstick_for,
            "unstick_throttle": sh.unstick_throttle, "unstick_speed": sh.unstick_speed,
        },
        "goal": {"radius": g.radius},
    }


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--onnx", required=True)
    p.add_argument("--env", required=True)
    p.add_argument("--out", required=True, help="path without extension")
    args = p.parse_args(argv)

    import onnxruntime as ort

    sess = ort.InferenceSession(args.onnx, providers=["CPUExecutionProvider"])
    size = int(sess.get_inputs()[0].shape[1])
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    onnx_out = out.with_suffix(".onnx")
    shutil.copyfile(args.onnx, onnx_out)
    bundle = build(load_env_config(args.env), onnx_out.name, size)
    out.with_suffix(".json").write_text(json.dumps(bundle, indent=2) + "\n")


if __name__ == "__main__":
    main()
