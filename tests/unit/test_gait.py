from __future__ import annotations

import math

import pytest

from humanoid_teleop.common.config import AppConfig
from humanoid_teleop.common.types import GaitMode
from humanoid_teleop.motion.gait import GaitDetector, GaitEstimate

RATE = 30.0


def _step_in_place(
    config: AppConfig, cadence: float, seconds: float, lift_deg: float = 50.0, lean_deg: float = 0.0
) -> list[GaitEstimate]:
    """Alternating hip flexion: one stride (two steps) per 2 / cadence seconds."""
    detector = GaitDetector(config.gait)
    out = []
    for k in range(round(seconds * RATE)):
        t = k / RATE
        phase = math.sin(math.pi * cadence * t)
        left = math.radians(lift_deg) * max(0.0, phase)
        right = math.radians(lift_deg) * max(0.0, -phase)
        out.append(detector.update(t, left, right, math.radians(lean_deg)))
    return out


@pytest.mark.parametrize(
    ("cadence", "mode"), [(1.2, GaitMode.WALK), (1.8, GaitMode.WALK), (3.0, GaitMode.RUN)]
)
def test_cadence_and_mode(config: AppConfig, cadence: float, mode: GaitMode) -> None:
    final = _step_in_place(config, cadence, 6.0)[-1]
    assert final.mode is mode
    assert final.cadence == pytest.approx(cadence, rel=0.05)
    assert final.speed == pytest.approx(GaitDetector(config.gait).speed_for(cadence), rel=0.05)
    assert 0.0 <= final.phase <= 1.0 and final.swing_leg in ("left", "right")


def test_walk_needs_alternating_steps(config: AppConfig) -> None:
    detector = GaitDetector(config.gait)
    for k in range(180):  # one knee pumping alone
        t = k / RATE
        estimate = detector.update(t, math.radians(50) * max(0.0, math.sin(4 * t)), 0.0, 0.0)
        assert estimate.mode is GaitMode.STAND


def test_small_lifts_are_not_steps(config: AppConfig) -> None:
    assert all(e.mode is GaitMode.STAND for e in _step_in_place(config, 1.8, 4.0, lift_deg=15.0))


def test_stopping_ends_the_gait_after_the_timeout(config: AppConfig) -> None:
    detector = GaitDetector(config.gait)
    walking = None
    for k in range(90):  # 3 s of walking in place
        t = k / RATE
        phase = math.sin(math.pi * 1.8 * t)
        left = math.radians(50) * max(0.0, phase)
        right = math.radians(50) * max(0.0, -phase)
        walking = detector.update(t, left, right, 0.0)
    assert walking is not None and walking.mode is GaitMode.WALK
    stopped = [detector.update(3.0 + k / RATE, 0.0, 0.0, 0.0) for k in range(45)]
    first_stand = next(i for i, e in enumerate(stopped) if e.mode is GaitMode.STAND) / RATE
    assert first_stand <= config.gait.step_timeout + 0.1


def test_leaning_back_walks_backward(config: AppConfig) -> None:
    final = _step_in_place(config, 1.8, 4.0, lean_deg=-15.0)[-1]
    assert final.direction == -1.0 and final.speed < 0.0


def test_hidden_legs_are_reported(config: AppConfig) -> None:
    estimate = GaitDetector(config.gait).update(0.0, math.nan, math.nan, 0.0)
    assert not estimate.observable and estimate.mode is GaitMode.STAND
