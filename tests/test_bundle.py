"""The phone's model bundle and golden dump are interfaces the Kotlin port reads; pin them."""

import gzip
import json
from pathlib import Path

import pytest

from selfdrive.config import load_env_config
from selfdrive.export.bundle import build
from selfdrive.link.golden import record
from selfdrive.link.phone import OnnxPolicy

ROOT = Path(__file__).resolve().parent.parent
DEMO_ENV = ROOT / "configs" / "env_waypoint_demo.yaml"
MODELS = ROOT / "car" / "android" / "src" / "main" / "assets" / "models"
GOLDEN = ROOT / "car" / "core" / "src" / "test" / "resources" / "golden" / "demo.jsonl.gz"

TOP_KEYS = {"schema", "onnx", "obs_size", "dt", "obs", "depth", "ultrasonic", "car", "shield",
            "goal"}


def test_bundle_keys_are_exactly_the_published_ones():
    b = build(load_env_config(DEMO_ENV), "m.onnx")
    assert set(b) == TOP_KEYS
    assert b["obs_size"] == 120
    assert b["obs"]["norm_steer_max"] == 0.4887
    assert b["ultrasonic"]["names"] == ["front", "left", "right", "back"]


def test_bundle_refuses_an_onnx_of_another_size():
    with pytest.raises(ValueError, match="120"):
        build(load_env_config(DEMO_ENV), "m.onnx", obs_size_onnx=119)


def test_checked_in_bundle_matches_the_config():
    path = MODELS / "waypoint_s2_patience.json"
    assert json.loads(path.read_text()) == build(load_env_config(DEMO_ENV), path.with_suffix(
        ".onnx").name, 120)


def test_golden_dump_is_reproducible():
    onnx = MODELS / "waypoint_s2_patience.onnx"
    cfg = load_env_config(DEMO_ENV)
    cfg.goal.arrival_from_odometry = True
    rows = list(record(cfg, OnnxPolicy(str(onnx)), [4000000], 40))
    with gzip.open(GOLDEN, "rt") as fh:
        head = json.loads(fh.readline())
        first = [json.loads(next(fh)) for _ in range(40)]
    assert head["bundle"]["obs_size"] == 120
    assert [r["frame"] for r in rows] == [r["frame"] for r in first]
    assert [r["obs"] for r in rows] == [r["obs"] for r in first]
