from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from humanoid_teleop.common.config import AppConfig, as_filter_kind
from humanoid_teleop.common.errors import ConfigError
from humanoid_teleop.perception.pose_types import NUM_LANDMARKS, PoseFrame
from humanoid_teleop.perception.temporal_filter import (
    ExponentialFilter,
    OneEuroFilter,
    PassThroughFilter,
    make_filter,
)

THRESHOLD = 0.5
HOLD = 0.25


def _frame(t: float, value: float, confidence: float = 1.0) -> PoseFrame:
    return PoseFrame(
        timestamp=t,
        capture_time=t,
        detected=True,
        image_size=(640, 480),
        image_points=np.full((NUM_LANDMARKS, 2), value),
        world_points=np.full((NUM_LANDMARKS, 3), value),
        confidence=np.full(NUM_LANDMARKS, confidence),
    )


def _euro(beta: float = 0.0) -> OneEuroFilter:
    return OneEuroFilter(1.0, beta, 1.0, THRESHOLD, HOLD)


def test_exponential_step_response_matches_its_time_constant() -> None:
    tau = 0.1
    filt = ExponentialFilter(tau, THRESHOLD, HOLD)
    filt.update(_frame(0.0, 0.0))
    out = None
    for k in range(1, 11):  # 100 Hz for exactly one time constant
        out = filt.update(_frame(k * 0.01, 1.0))
    assert out is not None
    assert out.world_points[0, 0] == pytest.approx(1 - math.exp(-1))


def test_exponential_smoothing_does_not_depend_on_frame_rate() -> None:
    def after_one_tau(rate: float) -> float:
        filt = ExponentialFilter(0.1, THRESHOLD, HOLD)
        filt.update(_frame(0.0, 0.0))
        frames = [filt.update(_frame(k / rate, 1.0)) for k in range(1, round(0.1 * rate) + 1)]
        return float(frames[-1].world_points[0, 0])

    assert after_one_tau(30.0) == pytest.approx(after_one_tau(120.0))


@pytest.mark.parametrize("kind", ["one_euro", "exponential"])
def test_constant_input_passes_unchanged(kind: str) -> None:
    filt = _euro() if kind == "one_euro" else ExponentialFilter(0.05, THRESHOLD, HOLD)
    for k in range(20):
        out = filt.update(_frame(k / 30, 0.7))
    np.testing.assert_allclose(out.world_points, 0.7)


def test_one_euro_removes_noise_on_a_still_target() -> None:
    rng = np.random.default_rng(0)
    filt = _euro()
    raw, filtered = [], []
    for k in range(300):
        frame = _frame(k / 30, 0.0)
        noisy = dataclasses.replace(frame, world_points=rng.normal(0, 0.01, (NUM_LANDMARKS, 3)))
        raw.append(noisy.world_points)
        filtered.append(filt.update(noisy).world_points)
    assert np.std(filtered[30:]) < 0.5 * np.std(raw[30:])


def test_one_euro_speed_term_cuts_lag_on_fast_motion() -> None:
    def lag_error(beta: float) -> float:
        filt = _euro(beta)
        out = [filt.update(_frame(k / 30, 2.0 * k / 30)).world_points[0, 0] for k in range(30)]
        return abs(float(out[-1]) - 2.0 * 29 / 30)

    assert lag_error(20.0) < 0.2 * lag_error(0.0)


def test_low_confidence_landmarks_are_held() -> None:
    filt = PassThroughFilter(THRESHOLD, HOLD)
    filt.update(_frame(0.0, 1.0))
    frame = _frame(0.1, 5.0)
    confidence = frame.confidence.copy()
    confidence[3] = 0.1
    out = filt.update(dataclasses.replace(frame, confidence=confidence))
    assert out.world_points[3, 0] == 1.0  # held
    assert out.world_points[4, 0] == 5.0  # updated
    assert out.confidence[3] == pytest.approx(0.1)  # the confidence is reported as is


def test_dropouts_are_bridged_then_released() -> None:
    filt = _euro()
    filt.update(_frame(0.0, 1.0))
    held = filt.update(PoseFrame.missing(0.2, 0.2, (640, 480)))
    assert held.detected and held.stale
    np.testing.assert_allclose(held.world_points, 1.0)
    gone = filt.update(PoseFrame.missing(0.3, 0.3, (640, 480)))
    assert not gone.detected
    # After the reset, a new detection starts fresh instead of blending.
    fresh = filt.update(_frame(0.4, 9.0))
    np.testing.assert_allclose(fresh.world_points, 9.0)
    assert not fresh.stale


def test_make_filter_builds_each_kind(config: AppConfig) -> None:
    assert isinstance(make_filter("none", config.filter, THRESHOLD), PassThroughFilter)
    assert isinstance(make_filter("exponential", config.filter, THRESHOLD), ExponentialFilter)
    assert isinstance(make_filter("one_euro", config.filter, THRESHOLD), OneEuroFilter)
    assert as_filter_kind("one_euro") == "one_euro"
    with pytest.raises(ConfigError, match="unknown filter"):
        as_filter_kind("kalman")


def test_invalid_filter_parameters_are_rejected() -> None:
    with pytest.raises(ValueError):
        ExponentialFilter(0.0, THRESHOLD, HOLD)
    with pytest.raises(ValueError):
        OneEuroFilter(0.0, 1.0, 1.0, THRESHOLD, HOLD)
