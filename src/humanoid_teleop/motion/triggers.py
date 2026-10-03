"""Debounced conditions: the building block of every intent.

A raw per-frame test ("is the head turned more than 20 degrees?") flickers
whenever the measurement sits near the threshold or a frame is noisy. Two
mechanisms make it a stable state:

* dwell times: the condition must hold for ``on_time`` before the trigger
  turns on, and fail for ``off_time`` before it turns off;
* hysteresis (``HysteresisTrigger``): a higher threshold to enter than to
  stay, so a value hovering at one threshold can't toggle the state.
"""

from __future__ import annotations

import math

from humanoid_teleop.common.config import TriggerConfig


class LowPass:
    """First-order low-pass on a scalar: y += (1 - exp(-dt / tau)) (x - y).

    NaN input (not observable) resets it and passes through.
    """

    def __init__(self, time_constant: float) -> None:
        if time_constant < 0.0:
            raise ValueError("time_constant must be non-negative")
        self._tau = time_constant
        self._value = math.nan
        self._time: float | None = None

    def reset(self) -> None:
        self._value = math.nan
        self._time = None

    def update(self, value: float, time: float) -> float:
        if math.isnan(value):
            self.reset()
            return value
        if self._time is None or math.isnan(self._value) or self._tau == 0.0:
            self._value = value
        else:
            alpha = 1.0 - math.exp(-max(0.0, time - self._time) / self._tau)
            self._value += alpha * (value - self._value)
        self._time = time
        return self._value


class DwellTrigger:
    def __init__(self, on_time: float, off_time: float) -> None:
        if on_time < 0.0 or off_time < 0.0:
            raise ValueError("dwell times must be non-negative")
        self._on_time = on_time
        self._off_time = off_time
        self.active = False
        self._since: float | None = None  # when the condition started disagreeing with `active`

    def reset(self) -> None:
        self.active = False
        self._since = None

    def update(self, condition: bool, time: float) -> bool:
        if condition == self.active:
            self._since = None
            return self.active
        if self._since is None:
            self._since = time
        if time - self._since >= (self._on_time if condition else self._off_time):
            self.active = condition
            self._since = None
        return self.active


class HysteresisTrigger:
    """On when ``value >= enter`` for on_time; off when ``value < exit`` for off_time.

    NaN (not observable) counts as below both thresholds.
    """

    def __init__(self, config: TriggerConfig) -> None:
        if config.exit > config.enter:
            raise ValueError("exit threshold must not exceed enter threshold")
        self._enter = config.enter
        self._exit = config.exit
        self._dwell = DwellTrigger(config.on_time, config.off_time)

    @property
    def active(self) -> bool:
        return self._dwell.active

    def reset(self) -> None:
        self._dwell.reset()

    def update(self, value: float, time: float) -> bool:
        threshold = self._exit if self._dwell.active else self._enter
        condition = not math.isnan(value) and value >= threshold
        return self._dwell.update(condition, time)
