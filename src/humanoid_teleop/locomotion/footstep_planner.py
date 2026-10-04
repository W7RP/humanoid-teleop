"""Footstep planning from a velocity command.

Footholds come from a unicycle body path. The path centre starts half a
stance width inside the stance foot; each step advances it by the step
velocity times the step period and turns it by the yaw rate, and the swing
foot lands half a width to its own side of the path. Planning from the body
path rather than from the last foot keeps a turn centred on the robot (turning
about the stance foot made the feet scissor and the robot fall).

Before planning, the command is clamped to the walking envelope and the step
velocity changes by a limited amount per step, so the first step is never a
full stride.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from humanoid_teleop.common.config import EnvelopeConfig, LocomotionConfig
from humanoid_teleop.common.math import FloatArray
from humanoid_teleop.common.types import LocomotionCommand

SIDES = ("left", "right")
OTHER = {"left": "right", "right": "left"}


def side_sign(side: str) -> float:
    return 1.0 if side == "left" else -1.0


def wrap(angle: float) -> float:
    """Into [-pi, pi). Foot yaw wraps; headings that keep counting must be compared wrapped."""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def rotation(yaw: float) -> FloatArray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s], [s, c]])


@dataclass(frozen=True)
class Foothold:
    position: FloatArray  # (3,) ankle position, world
    yaw: float


@dataclass(frozen=True)
class Footstep:
    side: str  # the foot that moves
    target: Foothold


def clamp_to_envelope(command: LocomotionCommand, envelope: EnvelopeConfig) -> LocomotionCommand:
    """The closest command the walking controller handles reliably."""
    yaw_rate = float(np.clip(command.yaw_rate, -envelope.yaw_rate_max, envelope.yaw_rate_max))
    if abs(yaw_rate) > envelope.turning_threshold:
        forward = float(np.clip(command.forward_velocity, 0.0, envelope.turning_forward_max))
        lateral = 0.0
    else:
        forward = float(
            np.clip(command.forward_velocity, -envelope.backward_max, envelope.forward_max)
        )
        lateral = float(
            np.clip(command.lateral_velocity, -envelope.lateral_max, envelope.lateral_max)
        )
    return LocomotionCommand(forward, lateral, yaw_rate, command.gait)


class StepVelocity:
    """The velocity the steps use, moving toward the command by a bounded amount per step."""

    def __init__(self, max_change: tuple[float, float, float]) -> None:
        self._max_change = np.array(max_change)
        self.value = np.zeros(3)

    def reset(self) -> None:
        self.value = np.zeros(3)

    def advance(self, command: LocomotionCommand) -> FloatArray:
        target = np.array([command.forward_velocity, command.lateral_velocity, command.yaw_rate])
        self.value = self.value + np.clip(target - self.value, -self._max_change, self._max_change)
        return self.value.copy()

    @property
    def is_zero(self) -> bool:
        return bool(np.all(np.abs(self.value) < 1e-9))


class FootstepPlanner:
    def __init__(self, config: LocomotionConfig, ankle_height: float) -> None:
        self._config = config
        self._ankle_height = ankle_height

    @property
    def step_period(self) -> float:
        return self._config.single_support + self._config.double_support

    def plan(
        self,
        stance: str,
        stance_foot: Foothold,
        velocity: FloatArray,
        heading: float,
        count: int,
    ) -> list[Footstep]:
        """``count`` footsteps; the last one closes the stance (zero velocity)."""
        half_width = self._config.step_width / 2.0
        period = self.step_period
        centre = stance_foot.position[:2] - rotation(stance_foot.yaw) @ np.array(
            [0.0, side_sign(stance) * half_width]
        )
        steps, side = [], stance
        for i in range(count):
            swing = OTHER[side]
            vx, vy, wz = velocity if i < count - 1 else (0.0, 0.0, 0.0)
            heading += wz * period
            centre = centre + rotation(heading) @ np.array([vx * period, vy * period])
            foot = centre + rotation(heading) @ np.array([0.0, side_sign(swing) * half_width])
            position = np.array([foot[0], foot[1], self._ankle_height])
            steps.append(Footstep(swing, Foothold(position, heading)))
            side = swing
        return steps
