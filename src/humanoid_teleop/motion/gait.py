"""Walking-in-place detection: steps, cadence, phase and gait mode.

Signal: d(t) = left hip flexion - right hip flexion (deg). Stepping in place
lifts the knees alternately, so d swings positive (left knee up) and negative
(right knee up). A step is d crossing +band on the left or -band on the
right, and steps must alternate, which rejects shifting weight on one leg.

* cadence: 1 / median of the last few step intervals (steps/s)
* phase: fraction of the expected step interval elapsed since the last step,
  with the swing leg being the one that last lifted
* intensity: mean peak |d| of the recent steps (how high the knees come up)
* mode: WALK once ``min_steps`` alternating steps arrive, RUN above a cadence
  threshold (with hysteresis); back to STAND when no step comes for
  ``step_timeout``
* direction: forward, or backward while the torso leans back

Cadence maps to a forward speed through a configurable piecewise-linear table.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np

from humanoid_teleop.common.config import GaitConfig
from humanoid_teleop.common.types import GaitMode


@dataclass(frozen=True)
class GaitEstimate:
    mode: GaitMode
    observable: bool  # both legs visible
    steps: int  # steps in the current gait bout
    cadence: float  # steps/s (0 when standing)
    phase: float  # 0..1 through the current step
    swing_leg: str | None  # "left" / "right": the leg that last lifted
    intensity: float  # mean peak hip-flexion difference of recent steps (deg)
    direction: float  # +1 forward, -1 backward
    speed: float  # m/s requested by the cadence (signed by direction)


class GaitDetector:
    def __init__(self, config: GaitConfig) -> None:
        self._config = config
        self._side = 0  # +1 left lifted last, -1 right, 0 none yet
        self._step_times: deque[float] = deque(maxlen=config.cadence_window + 1)
        self._peaks: deque[float] = deque(maxlen=config.cadence_window)
        self._current_peak = 0.0
        self._steps = 0
        self._running = False

    def reset(self) -> None:
        self._side = 0
        self._step_times.clear()
        self._peaks.clear()
        self._current_peak = 0.0
        self._steps = 0
        self._running = False

    def speed_for(self, cadence: float) -> float:
        c = self._config
        return float(np.interp(cadence, c.speed_cadences, c.speed_values))

    def update(
        self, time: float, left_hip: float, right_hip: float, torso_pitch: float
    ) -> GaitEstimate:
        c = self._config
        observable = not (math.isnan(left_hip) or math.isnan(right_hip))
        if observable:
            self._detect_step(time, math.degrees(left_hip - right_hip))
        last = self._step_times[-1] if self._step_times else -math.inf
        if time - last > c.step_timeout:
            self.reset()
        intervals = np.diff(np.array(self._step_times))
        cadence = 1.0 / float(np.median(intervals)) if len(intervals) else 0.0
        walking = self._steps >= c.min_steps and cadence > 0.0
        if not walking:
            self._running = False
            mode = GaitMode.STAND
        else:
            threshold = c.run_exit_cadence if self._running else c.run_enter_cadence
            self._running = cadence >= threshold
            mode = GaitMode.RUN if self._running else GaitMode.WALK
        backward = not math.isnan(torso_pitch) and math.degrees(torso_pitch) < -c.backward_lean_deg
        direction = -1.0 if backward else 1.0
        phase = 0.0
        if walking:
            phase = min(1.0, (time - last) * cadence)
        return GaitEstimate(
            mode=mode,
            observable=observable,
            steps=self._steps,
            cadence=cadence if walking else 0.0,
            phase=phase,
            swing_leg={1: "left", -1: "right"}.get(self._side) if walking else None,
            intensity=float(np.mean(self._peaks)) if self._peaks else 0.0,
            direction=direction,
            speed=direction * self.speed_for(cadence) if walking else 0.0,
        )

    def _detect_step(self, time: float, difference: float) -> None:
        c = self._config
        self._current_peak = max(self._current_peak, abs(difference))
        if difference > c.lift_band_deg and self._side != 1:
            side = 1
        elif difference < -c.lift_band_deg and self._side != -1:
            side = -1
        else:
            return
        if self._step_times and time - self._step_times[-1] < c.min_step_interval:
            return
        if self._side != 0:
            self._peaks.append(self._current_peak)
        self._current_peak = abs(difference)
        self._side = side
        self._step_times.append(time)
        self._steps += 1
