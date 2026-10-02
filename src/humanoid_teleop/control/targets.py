"""Upper-body commands: merging, rate limiting and gravity feedforward.

Teleoperation targets arrive at camera rate (30 Hz) and can jump, while the
controller runs at 500 Hz. Each control step the reference moves toward the
command at no more than ``max_velocity`` (rad/s), which turns a step into a
ramp. Joints the command leaves as NaN, or every driven joint when no command
is active, head back to the standing posture through the same limiter, so
switching teleoperation on or off is never a jump.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from humanoid_teleop.common.math import FloatArray
from humanoid_teleop.common.types import RobotState
from humanoid_teleop.kinematics.robot_model import KinematicModel


@dataclass(frozen=True)
class UpperBodyCommand:
    joint_targets: FloatArray  # one per joint; NaN = use the standing posture
    timestamp: float  # source time of the pose it came from


class TargetShaper:
    def __init__(self, posture: FloatArray, driven: np.ndarray, max_velocity: float) -> None:
        if max_velocity <= 0.0:
            raise ValueError("max_velocity must be positive")
        self._posture = np.asarray(posture, dtype=np.float64)
        self._driven = np.asarray(driven, dtype=bool)
        self._max_velocity = max_velocity
        self._reference = self._posture.copy()
        self._velocity = np.zeros_like(self._posture)
        self._time: float | None = None

    @property
    def reference(self) -> FloatArray:
        return self._reference.copy()

    @property
    def velocity(self) -> FloatArray:
        """How fast the reference moved over the last update (rad/s), for PD feedforward."""
        return self._velocity.copy()

    def reset(self) -> None:
        self._reference = self._posture.copy()
        self._velocity = np.zeros_like(self._posture)
        self._time = None

    def update(self, command: UpperBodyCommand | None, time: float) -> FloatArray:
        desired = self._posture.copy()
        if command is not None:
            wanted = self._driven & ~np.isnan(command.joint_targets)
            desired[wanted] = command.joint_targets[wanted]
        dt = 0.0 if self._time is None else max(0.0, time - self._time)
        self._time = time
        limit = self._max_velocity * dt
        step = np.clip(desired - self._reference, -limit, limit)
        self._reference = self._reference + step
        if dt > 0.0:
            self._velocity = step / dt
        return self._reference.copy()


class GravityCompensation:
    """Torques that hold the driven joints against gravity in the measured posture."""

    def __init__(self, kinematics: KinematicModel, driven: np.ndarray) -> None:
        self._kin = kinematics
        self._mask = np.asarray(driven, dtype=bool)

    def torques(self, state: RobotState) -> FloatArray:
        self._kin.set_configuration(state.joint_positions, state.base_orientation)
        return np.where(self._mask, self._kin.gravity_torques(), 0.0)
