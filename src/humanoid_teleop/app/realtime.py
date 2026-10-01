"""Pacing fixed-step physics against a wall clock."""

from __future__ import annotations

import math


class RealTimeStepper:
    """Converts elapsed wall time into a whole number of physics steps.

    Fractional steps carry over between frames, so over many frames simulated
    time tracks ``speed * wall time``. If the host cannot keep up, at most
    ``max_steps_per_frame`` steps run per frame and the backlog is dropped:
    the simulation slows down instead of freezing the UI in a catch-up burst.
    """

    def __init__(self, timestep: float, max_steps_per_frame: int, speed: float = 1.0) -> None:
        if timestep <= 0.0:
            raise ValueError("timestep must be positive")
        if max_steps_per_frame < 1:
            raise ValueError("max_steps_per_frame must be at least 1")
        self._timestep = timestep
        self._max_steps = max_steps_per_frame
        self._pending_sim_time = 0.0
        self.speed = speed

    @property
    def speed(self) -> float:
        return self._speed

    @speed.setter
    def speed(self, value: float) -> None:
        if not value > 0.0:
            raise ValueError("speed must be positive")
        self._speed = value

    def reset(self) -> None:
        self._pending_sim_time = 0.0

    def steps_for(self, wall_elapsed: float) -> int:
        if wall_elapsed < 0.0:
            raise ValueError("wall_elapsed must be non-negative")
        self._pending_sim_time += wall_elapsed * self._speed
        # The relative epsilon keeps e.g. 0.006 / 0.002 from flooring to 2.
        steps = math.floor(self._pending_sim_time / self._timestep * (1.0 + 1e-9))
        if steps > self._max_steps:
            self._pending_sim_time = 0.0
            return self._max_steps
        self._pending_sim_time = max(0.0, self._pending_sim_time - steps * self._timestep)
        return steps
