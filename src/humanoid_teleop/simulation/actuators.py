"""Physical limits of the joint motors.

A controller may request any torque; the motor delivers what its torque-speed
envelope allows at the current joint velocity. That is a property of the
hardware, so it lives on the physics side and is re-evaluated every physics
step, not once per control period.

Envelope (per joint, torque limit T, speed limit W, knee speed W_k = f W):

* braking (torque opposes velocity): |tau| <= T
* driving (same sign):  |tau| <= T                       for |w| <= W_k
                        |tau| <= T (W - |w|) / (W - W_k)  for W_k < |w| < W
                        tau = 0                           for |w| >= W
"""

from __future__ import annotations

import numpy as np

from humanoid_teleop.common.math import FloatArray


class MotorModel:
    def __init__(
        self, torque_limits: FloatArray, velocity_limits: FloatArray, knee_fraction: float
    ) -> None:
        if torque_limits.shape != velocity_limits.shape:
            raise ValueError("torque and velocity limits must have the same shape")
        if np.any(velocity_limits <= 0.0) or np.any(torque_limits <= 0.0):
            raise ValueError("motor limits must be positive")
        if not 0.0 <= knee_fraction < 1.0:
            raise ValueError("knee_fraction must be in [0, 1)")
        self._torque_limits = np.asarray(torque_limits, dtype=np.float64)
        self._velocity_limits = np.asarray(velocity_limits, dtype=np.float64)
        self._knee = knee_fraction * self._velocity_limits

    @property
    def torque_limits(self) -> FloatArray:
        return self._torque_limits

    @property
    def velocity_limits(self) -> FloatArray:
        return self._velocity_limits

    def available_torque(self, command: FloatArray, velocity: FloatArray) -> FloatArray:
        """Torque the motors actually deliver for ``command`` at joint ``velocity``."""
        speed = np.abs(velocity)
        derating = np.clip(
            (self._velocity_limits - speed) / (self._velocity_limits - self._knee), 0.0, 1.0
        )
        driving = command * velocity > 0.0
        limit = np.where(driving, self._torque_limits * derating, self._torque_limits)
        return np.clip(command, -limit, limit)
