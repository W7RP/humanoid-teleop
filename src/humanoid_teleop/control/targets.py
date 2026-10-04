"""Teleoperation commands: merging, rate limiting and gravity feedforward.

A ``TeleopCommand`` carries joint targets for the operator-driven joints
(waist and arms, NaN = keep the posture) and a crouch depth, which moves the
stance between the standing and crouched postures. Targets arrive at camera
rate (30 Hz) and can jump, while the controller runs at 500 Hz. Each control
step the reference moves toward the desired posture no faster than a
per-joint velocity limit (slower for the legs), which turns a step into a
ramp. Without a command the reference eases back to the standing posture
through the same limiter, so switching teleoperation on or off is never a
jump.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from humanoid_teleop.common.math import FloatArray
from humanoid_teleop.common.types import RobotState
from humanoid_teleop.kinematics.robot_model import KinematicModel


@dataclass(frozen=True)
class TeleopCommand:
    joint_targets: FloatArray  # one per joint; NaN = use the stance posture
    crouch_depth: float  # 0 standing .. 1 fully crouched
    timestamp: float  # source time of the pose it came from


@dataclass(frozen=True)
class Stance:
    """Postures between standing (depth 0) and fully crouched (depth 1)."""

    standing: FloatArray
    crouched: FloatArray

    @property
    def crouch_joints(self) -> np.ndarray:
        return np.asarray(self.standing != self.crouched)

    def posture(self, depth: float) -> FloatArray:
        weight = min(1.0, max(0.0, depth))
        return np.asarray(self.standing + weight * (self.crouched - self.standing))


def desired_posture(
    command: TeleopCommand | None, stance: Stance, driven: np.ndarray
) -> FloatArray:
    """The posture a command asks for: stance at its crouch depth, driven joints overlaid."""
    if command is None:
        return stance.standing.copy()
    desired = stance.posture(command.crouch_depth)
    wanted = np.asarray(driven, dtype=bool) & ~np.isnan(command.joint_targets)
    desired[wanted] = command.joint_targets[wanted]
    return desired


class TargetShaper:
    """Moves a joint reference toward a desired posture at limited joint speed."""

    def __init__(self, initial: FloatArray, max_velocity: FloatArray | float) -> None:
        limits = np.broadcast_to(np.asarray(max_velocity, dtype=np.float64), np.shape(initial))
        if np.any(limits <= 0.0):
            raise ValueError("max_velocity must be positive")
        self._initial = np.asarray(initial, dtype=np.float64)
        self._max_velocity = limits.copy()
        self._reference = self._initial.copy()
        self._velocity = np.zeros_like(self._initial)
        self._time: float | None = None

    @property
    def reference(self) -> FloatArray:
        return self._reference.copy()

    @property
    def velocity(self) -> FloatArray:
        """How fast the reference moved over the last update (rad/s), for PD feedforward."""
        return self._velocity.copy()

    def reset(self) -> None:
        self._reference = self._initial.copy()
        self._velocity = np.zeros_like(self._initial)
        self._time = None

    def update(
        self, desired: FloatArray, time: float, speed_cap: float | None = None
    ) -> FloatArray:
        """``speed_cap`` (rad/s) lowers every joint's limit for this update."""
        dt = 0.0 if self._time is None else max(0.0, time - self._time)
        self._time = time
        max_velocity = (
            self._max_velocity if speed_cap is None else np.minimum(self._max_velocity, speed_cap)
        )
        limit = max_velocity * dt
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
