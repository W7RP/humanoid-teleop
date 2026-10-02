"""Temporal filtering of landmark tracks.

Raw pose estimates jitter frame to frame. A filter trades that jitter
against lag; which trade is right depends on the use, so the strategy is
pluggable (``filter.kind`` in the config):

* ``none``         pass-through (still applies the dropout handling below)
* ``exponential``  first-order low-pass, alpha = 1 - exp(-dt / tau), so the
                   smoothing is the same whatever the frame rate
* ``one_euro``     the One Euro filter (Casiez, Roussel & Vogel, CHI 2012): a
                   low-pass whose cutoff rises with speed, so slow motion is
                   smoothed hard and fast motion follows with little lag

All filters share two behaviours:

* A landmark below the confidence threshold is not updated: the filter keeps
  its last good estimate rather than following an occluded or guessed point.
* When the whole pose drops out, the last filtered pose is held (marked
  ``stale``) for ``hold_time`` seconds, then the filter resets and reports
  nothing, so a brief detection miss doesn't make downstream layers jump.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import replace
from typing import Protocol

import numpy as np

from humanoid_teleop.common.config import FilterConfig, FilterKind
from humanoid_teleop.common.math import FloatArray
from humanoid_teleop.perception.pose_types import PoseFrame


class PoseFilter(Protocol):
    def update(self, pose: PoseFrame) -> PoseFrame: ...

    def reset(self) -> None: ...


def _stack(pose: PoseFrame) -> FloatArray:
    """Image and world coordinates side by side: (N, 5)."""
    return np.hstack([pose.image_points, pose.world_points])


class _TrackFilter(ABC):
    """Dropout and confidence handling shared by every filter."""

    def __init__(self, confidence_threshold: float, hold_time: float) -> None:
        self._threshold = confidence_threshold
        self._hold_time = hold_time
        self._last: PoseFrame | None = None
        self._last_detected_at = -math.inf

    def reset(self) -> None:
        self._last = None
        self._last_detected_at = -math.inf
        self._reset_state()

    def update(self, pose: PoseFrame) -> PoseFrame:
        if not pose.detected:
            if (
                self._last is not None
                and pose.timestamp - self._last_detected_at <= self._hold_time
            ):
                return replace(
                    self._last,
                    timestamp=pose.timestamp,
                    capture_time=pose.capture_time,
                    stale=True,
                )
            self.reset()
            return pose
        values = _stack(pose)
        trusted = pose.confidence >= self._threshold
        if self._last is None:
            filtered = self._initialize(values)
        else:
            dt = pose.timestamp - self._last.timestamp
            filtered = self._smooth(values, trusted, dt) if dt > 0.0 else _stack(self._last)
        self._last = pose.with_points(filtered[:, :2], filtered[:, 2:])
        self._last_detected_at = pose.timestamp
        return self._last

    @abstractmethod
    def _initialize(self, values: FloatArray) -> FloatArray: ...

    @abstractmethod
    def _smooth(self, values: FloatArray, trusted: np.ndarray, dt: float) -> FloatArray:
        """New estimates; rows where ``trusted`` is False must keep their old value."""

    @abstractmethod
    def _reset_state(self) -> None: ...


class PassThroughFilter(_TrackFilter):
    def __init__(self, confidence_threshold: float, hold_time: float) -> None:
        super().__init__(confidence_threshold, hold_time)
        self._held: FloatArray | None = None

    def _initialize(self, values: FloatArray) -> FloatArray:
        self._held = values.copy()
        return values

    def _smooth(self, values: FloatArray, trusted: np.ndarray, dt: float) -> FloatArray:
        if self._held is None:
            return self._initialize(values)
        self._held = np.where(trusted[:, None], values, self._held)
        return self._held.copy()

    def _reset_state(self) -> None:
        self._held = None


class ExponentialFilter(_TrackFilter):
    def __init__(self, time_constant: float, confidence_threshold: float, hold_time: float):
        super().__init__(confidence_threshold, hold_time)
        if time_constant <= 0.0:
            raise ValueError("time_constant must be positive")
        self._tau = time_constant
        self._state: FloatArray | None = None

    def _initialize(self, values: FloatArray) -> FloatArray:
        self._state = values.copy()
        return values

    def _smooth(self, values: FloatArray, trusted: np.ndarray, dt: float) -> FloatArray:
        if self._state is None:
            return self._initialize(values)
        alpha = 1.0 - math.exp(-dt / self._tau)
        updated = self._state + alpha * (values - self._state)
        self._state = np.where(trusted[:, None], updated, self._state)
        return self._state.copy()

    def _reset_state(self) -> None:
        self._state = None


def _smoothing_factor(cutoff: FloatArray | float, dt: float) -> FloatArray:
    tau = 1.0 / (2.0 * math.pi * np.asarray(cutoff))
    return np.asarray(1.0 / (1.0 + tau / dt))


class OneEuroFilter(_TrackFilter):
    """Per-coordinate One Euro filter.

    x_hat = x_hat + a (x - x_hat), with a from cutoff = min_cutoff + beta |dx_hat|,
    where dx_hat is the low-passed (at derivative_cutoff) speed.
    """

    def __init__(
        self,
        min_cutoff: float,
        beta: float,
        derivative_cutoff: float,
        confidence_threshold: float,
        hold_time: float,
    ) -> None:
        super().__init__(confidence_threshold, hold_time)
        if min_cutoff <= 0.0 or derivative_cutoff <= 0.0 or beta < 0.0:
            raise ValueError("One Euro cutoffs must be positive and beta non-negative")
        self._min_cutoff = min_cutoff
        self._beta = beta
        self._d_cutoff = derivative_cutoff
        self._value: FloatArray | None = None
        self._speed: FloatArray | None = None

    def _initialize(self, values: FloatArray) -> FloatArray:
        self._value = values.copy()
        self._speed = np.zeros_like(values)
        return values

    def _smooth(self, values: FloatArray, trusted: np.ndarray, dt: float) -> FloatArray:
        if self._value is None or self._speed is None:
            return self._initialize(values)
        raw_speed = (values - self._value) / dt
        speed = self._speed + _smoothing_factor(self._d_cutoff, dt) * (raw_speed - self._speed)
        cutoff = self._min_cutoff + self._beta * np.abs(speed)
        value = self._value + _smoothing_factor(cutoff, dt) * (values - self._value)
        keep = trusted[:, None]
        self._value = np.where(keep, value, self._value)
        self._speed = np.where(keep, speed, self._speed)
        return self._value.copy()

    def _reset_state(self) -> None:
        self._value = None
        self._speed = None


def make_filter(kind: FilterKind, config: FilterConfig, confidence_threshold: float) -> PoseFilter:
    if kind == "none":
        return PassThroughFilter(confidence_threshold, config.hold_time)
    if kind == "exponential":
        return ExponentialFilter(
            config.exponential_time_constant, confidence_threshold, config.hold_time
        )
    if kind == "one_euro":
        return OneEuroFilter(
            config.one_euro_min_cutoff,
            config.one_euro_beta,
            config.one_euro_derivative_cutoff,
            confidence_threshold,
            config.hold_time,
        )
    raise ValueError(f"unknown filter kind {kind!r}")
