"""Joint-space PD control: the innermost loop, closest to the motors.

    tau = kp (q_ref - q) + kd (qd_ref - qd) + tau_ff

Position targets are clamped into the joint range first, so a target outside
the mechanism's reach does not wind the joint into its end stop; torques are
clamped to the actuator limits.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from humanoid_teleop.common.math import FloatArray


@dataclass(frozen=True)
class JointTargets:
    """What the higher layers want from each joint."""

    positions: FloatArray
    velocities: FloatArray
    feedforward: FloatArray  # N m added on top of the PD terms

    @classmethod
    def hold(cls, positions: FloatArray) -> JointTargets:
        zeros = np.zeros_like(positions)
        return cls(np.asarray(positions, dtype=np.float64), zeros, zeros.copy())


class JointPDController:
    def __init__(
        self,
        kp: FloatArray,
        kd: FloatArray,
        position_lower: FloatArray,
        position_upper: FloatArray,
        torque_limits: FloatArray,
    ) -> None:
        shapes = {np.shape(a) for a in (kp, kd, position_lower, position_upper, torque_limits)}
        if len(shapes) != 1:
            raise ValueError("all per-joint arrays must have the same shape")
        if np.any(kp < 0.0) or np.any(kd < 0.0):
            raise ValueError("gains must be non-negative")
        self._kp = np.asarray(kp, dtype=np.float64)
        self._kd = np.asarray(kd, dtype=np.float64)
        self._lower = position_lower
        self._upper = position_upper
        self._torque_limits = torque_limits

    @property
    def kp(self) -> FloatArray:
        return self._kp

    @property
    def kd(self) -> FloatArray:
        return self._kd

    def torques(
        self,
        targets: JointTargets,
        q: FloatArray,
        qd: FloatArray,
        kp: FloatArray | None = None,
        kd: FloatArray | None = None,
    ) -> FloatArray:
        """PD + feedforward; ``kp``/``kd`` override the configured gains for this call."""
        kp = self._kp if kp is None else kp
        kd = self._kd if kd is None else kd
        q_ref = np.clip(targets.positions, self._lower, self._upper)
        tau = kp * (q_ref - q) + kd * (targets.velocities - qd) + targets.feedforward
        return np.clip(tau, -self._torque_limits, self._torque_limits)
