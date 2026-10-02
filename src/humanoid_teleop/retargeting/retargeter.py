"""Human skeleton -> robot upper-body goals.

Proportions differ (the G1's arm is about 75 % of an adult's), so positions
are not copied. Each human limb contributes only its direction, which is
replayed from the robot's own shoulder with the robot's own segment lengths:

    elbow_goal = S_robot + L_upper * d_upper_arm
    hand_goal  = elbow_goal + L_forearm * d_forearm

Both skeletons use the same body-frame convention (x forward, y left, z up,
attached to the torso), so directions transfer without a change of axes.
The operator's left arm drives the robot's left arm: teleoperation, not a
mirror.

Rest pose: the robot's natural hanging arm points slightly outward (its
hips are wide), while a relaxed human arm hangs straight down. Directions are
therefore turned outward about the forward axis by ``neutral_abduction``,
scaled by w = max(0, 1 - elevation / 90 deg): fully at rest, not at all at
shoulder height and above, continuous in between.

Waist: head yaw becomes waist yaw (the G1 has no neck), and torso lean becomes
waist roll and pitch, all scaled and limited. Because a waist yaw for looking
turns the robot's torso but not the operator's, the arm goals are rotated
back by it. Otherwise the arms would swing every time the operator looked
around.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from humanoid_teleop.common.config import RetargetingConfig
from humanoid_teleop.common.math import FloatArray
from humanoid_teleop.motion.human_skeleton import HumanSkeleton
from humanoid_teleop.retargeting.mappings import ArmGeometry


@dataclass(frozen=True)
class ArmGoal:
    elbow: FloatArray  # robot torso frame (m)
    hand: FloatArray


@dataclass(frozen=True)
class UpperBodyGoal:
    timestamp: float
    left_arm: ArmGoal | None  # None: the operator's arm isn't observable
    right_arm: ArmGoal | None
    waist_yaw: float | None  # rad; None: keep the standing posture
    waist_roll: float | None
    waist_pitch: float | None

    def arm(self, side: str) -> ArmGoal | None:
        return self.left_arm if side == "left" else self.right_arm


def _rot_x(angle: float) -> FloatArray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def _rot_z(angle: float) -> FloatArray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _scaled(value: float, gain: float, limit: float) -> float | None:
    if math.isnan(value):
        return None
    return max(-limit, min(limit, gain * value))


class Retargeter:
    def __init__(self, config: RetargetingConfig, arms: dict[str, ArmGeometry]) -> None:
        self._config = config
        self._arms = arms

    def goal(self, skeleton: HumanSkeleton) -> UpperBodyGoal:
        c = self._config
        angles = skeleton.angles
        waist_yaw = _scaled(
            angles.head_yaw, c.head_yaw_to_waist_yaw, math.radians(c.max_waist_yaw_deg)
        )
        lean_limit = math.radians(c.max_waist_lean_deg)
        undo_yaw = _rot_z(-(waist_yaw or 0.0))
        return UpperBodyGoal(
            timestamp=skeleton.timestamp,
            left_arm=self._arm_goal(skeleton, "left", undo_yaw),
            right_arm=self._arm_goal(skeleton, "right", undo_yaw),
            waist_yaw=waist_yaw,
            waist_roll=_scaled(angles.torso_roll, c.torso_roll_gain, lean_limit),
            waist_pitch=_scaled(angles.torso_pitch, c.torso_pitch_gain, lean_limit),
        )

    def _arm_goal(self, skeleton: HumanSkeleton, side: str, undo_yaw: FloatArray) -> ArmGoal | None:
        upper = getattr(skeleton.limbs, f"{side}_upper_arm")
        forearm = getattr(skeleton.limbs, f"{side}_forearm")
        if np.any(np.isnan(upper)) or np.any(np.isnan(forearm)):
            return None
        arm = self._arms[side]
        outward = 1.0 if side == "left" else -1.0
        offset = self._rest_offset(upper, outward)
        elbow = arm.shoulder + arm.upper_arm_length * (undo_yaw @ offset @ upper)
        hand = elbow + arm.forearm_length * (undo_yaw @ offset @ forearm)
        return ArmGoal(elbow=elbow, hand=hand)

    def _rest_offset(self, upper_arm: FloatArray, outward: float) -> FloatArray:
        """Rotation about x turning a hanging arm outward, fading out as it rises."""
        elevation = math.acos(max(-1.0, min(1.0, -float(upper_arm[2]))))
        weight = max(0.0, 1.0 - elevation / (math.pi / 2))
        # R_x(a) (0, 0, -1) = (0, sin a, -cos a): positive a swings a hanging arm
        # toward +y, which is outward for the left arm.
        return _rot_x(outward * weight * math.radians(self._config.neutral_abduction_deg))
