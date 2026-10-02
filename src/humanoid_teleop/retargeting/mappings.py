"""Robot-side geometry that retargeting maps human motion onto."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from humanoid_teleop.common.config import ArmConfig, KeepOutConfig
from humanoid_teleop.common.math import FloatArray
from humanoid_teleop.kinematics.robot_model import KinematicModel


@dataclass(frozen=True)
class ArmGeometry:
    """One robot arm, measured in the torso frame at a reference posture."""

    side: str
    shoulder: FloatArray  # shoulder centre in the torso frame (m)
    upper_arm_length: float  # shoulder -> elbow (m)
    forearm_length: float  # elbow -> hand point (m)
    joints: np.ndarray  # RobotDescription indices of this arm's joints
    elbow_body: int
    hand_body: int
    hand_offset: FloatArray

    @property
    def reach(self) -> float:
        return self.upper_arm_length + self.forearm_length


def measure_arm(
    kinematics: KinematicModel,
    side: str,
    arm: ArmConfig,
    torso: int,
    straight_arm: FloatArray,
) -> ArmGeometry:
    """Segment lengths come from a configuration with the arm straight."""
    robot = kinematics.robot
    prefix = f"{side}_"
    joints = np.array(
        [
            i
            for i, name in enumerate(robot.joint_names)
            if name.startswith(prefix) and any(p in name for p in ("shoulder", "elbow", "wrist"))
        ]
    )
    kinematics.set_configuration(straight_arm)
    shoulder_body = kinematics.body_id(arm.shoulder_body)
    elbow_body = kinematics.body_id(arm.elbow_body)
    hand_body = kinematics.body_id(arm.hand_body)
    offset = np.array(arm.hand_offset)
    zero = np.zeros(3)
    shoulder = kinematics.point(shoulder_body, zero, torso)
    elbow = kinematics.point(elbow_body, zero, torso)
    hand = kinematics.point(hand_body, offset, torso)
    return ArmGeometry(
        side=side,
        shoulder=shoulder,
        upper_arm_length=float(np.linalg.norm(elbow - shoulder)),
        forearm_length=float(np.linalg.norm(hand - elbow)),
        joints=joints,
        elbow_body=elbow_body,
        hand_body=hand_body,
        hand_offset=offset,
    )


@dataclass(frozen=True)
class KeepOutBox:
    """Axis-aligned box in the torso frame that hand and elbow goals must avoid."""

    body: str
    lower: FloatArray
    upper: FloatArray
    exit: str  # "side": out to the arm's own side; "front": forward

    def contains(self, point: FloatArray) -> bool:
        return bool(np.all(point > self.lower) and np.all(point < self.upper))


def keep_out_boxes(
    kinematics: KinematicModel,
    bodies: tuple[KeepOutConfig, ...],
    torso: int,
    configuration: FloatArray,
    margin: float,
) -> list[KeepOutBox]:
    """Bounding boxes of each body's collision geometry at ``configuration``, grown by ``margin``.

    Recomputed whenever the waist moves: the hips move relative to the torso
    when it leans or turns.
    """
    kinematics.set_configuration(configuration)
    boxes = []
    for entry in bodies:
        corners = kinematics.collision_corners(kinematics.body_id(entry.body), torso)
        if len(corners) == 0:
            continue
        boxes.append(
            KeepOutBox(
                entry.body, corners.min(axis=0) - margin, corners.max(axis=0) + margin, entry.exit
            )
        )
    return boxes


def push_out(point: FloatArray, boxes: list[KeepOutBox], outward: float) -> FloatArray:
    """Move ``point`` out of every box it is in, along that box's exit direction.

    ``outward`` is +1 for the left arm (+y) and -1 for the right. A fixed exit
    per box keeps the result continuous as the point moves.
    """
    result = np.array(point, dtype=np.float64)
    for _ in range(2):  # a push out of one box can land in a neighbour
        for box in boxes:
            if not box.contains(result):
                continue
            if box.exit == "side":
                result[1] = box.upper[1] if outward > 0 else box.lower[1]
            else:
                result[0] = box.upper[0]
    return result
