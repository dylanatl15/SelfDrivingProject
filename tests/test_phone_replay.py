"""phone_replay against the committed golden dump, dressed up as a phone step log."""

import gzip
import json
from pathlib import Path

import pytest

from selfdrive.config import load_env_config
from selfdrive.link import phone_replay
from selfdrive.link.protocol import decode_telemetry

ROOT = Path(__file__).resolve().parent.parent
GOLDEN = ROOT / "car/core/src/test/resources/golden/demo.jsonl.gz"
ENV = ROOT / "configs/env_waypoint_demo.yaml"


def phone_rows(limit=300):
    with gzip.open(GOLDEN, "rt") as fh:
        lines = fh.read().splitlines()
    rows = []
    for line in lines[1: 1 + limit]:
        r = json.loads(line)
        t = decode_telemetry(r["telemetry"])
        r["telemetry"] = [t.seq, t.speed_mps, t.steer_deg, t.us_front_m, t.us_left_m,
                          t.us_right_m, t.us_back_m, t.flags]
        r.update(mode="AUTO", source="NONE", steer=0.0, throttle=0.0)
        rows.append(r)
    return rows


@pytest.fixture(scope="module")
def cfg():
    c = load_env_config(str(ENV))
    c.goal.arrival_from_odometry = True
    return c


def test_golden_steps_replay_clean(cfg):
    results = list(phone_replay.replay(cfg, phone_rows()))
    assert len(results) == 300
    assert max(d for _, _, d, _, _ in results) < phone_replay.TOL
    assert all(m for _, _, _, m, _ in results)


def test_a_wrong_frame_and_a_wrong_observation_are_reported(cfg):
    rows = phone_rows(60)
    rows[40]["frame"] = "$C,0,0.0,0.000*00"
    rows[50]["obs"][3] += 0.5
    out = list(phone_replay.replay(cfg, rows))
    assert [i for i, _, _, m, _ in out if m is False] == [40]
    assert [i for i, _, d, _, _ in out if d > phone_replay.TOL] == [50]


def test_non_auto_steps_do_not_need_an_action(cfg):
    rows = phone_rows(30)
    for r in rows[10:20]:
        r.update(mode="MANUAL", action=None, steer=0.25, throttle=0.5)
    out = list(phone_replay.replay(cfg, rows))
    assert all(m is None for _, _, _, m, _ in out[10:20])
    assert all(m is not None for _, _, _, m, _ in out[:10])
