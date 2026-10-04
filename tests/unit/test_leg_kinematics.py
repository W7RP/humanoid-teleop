from __future__ import annotations

import math

import numpy as np
import pytest

from humanoid_teleop.common.config import AppConfig
from humanoid_teleop.kinematics.robot_model import KinematicModel
from humanoid_teleop.locomotion.leg_kinematics import LegKinematics, yaw_matrix

FEET = {"left": "left_ankle_roll_link", "right": "right_ankle_roll_link"}


@pytest.fixture
def legs(kinematics: KinematicModel, posture: np.ndarray, config: AppConfig) -> LegKinematics:
    return LegKinematics(
        kinematics, posture, FEET, config.locomotion.ik_iterations, config.locomotion.ik_damping
    )


@pytest.mark.parametrize(
    ("shift", "yaw"),
    [((0.0, 0.0, 0.0), 0.0), ((0.08, 0.02, 0.04), 0.0), ((-0.05, -0.03, 0.02), 0.25)],
)
def test_leg_places_the_foot_at_the_target_pose(
    legs: LegKinematics,
    kinematics: KinematicModel,
    posture: np.ndarray,
    shift: tuple[float, float, float],
    yaw: float,
) -> None:
    pelvis = kinematics.body_id("pelvis")
    foot = kinematics.body_id(FEET["right"])
    kinematics.set_configuration(posture)
    start = kinematics.point(foot, np.zeros(3), pelvis)
    target = start + np.array(shift)
    q = legs.solve("right", np.zeros(3), np.eye(3), target, yaw)

    pose = posture.copy()
    pose[legs.joints["right"]] = q
    kinematics.set_configuration(pose)
    np.testing.assert_allclose(kinematics.point(foot, np.zeros(3), pelvis), target, atol=1e-3)
    # The sole stays flat and turns to the commanded heading.
    toe = kinematics.point(foot, np.array([0.1, 0.0, 0.0]), pelvis) - target
    assert toe[2] == pytest.approx(0.0, abs=1e-3)
    assert math.atan2(toe[1], toe[0]) == pytest.approx(yaw, abs=0.01)


def test_pelvis_pose_is_relative(
    legs: LegKinematics, kinematics: KinematicModel, posture: np.ndarray
) -> None:
    """Moving the pelvis and the foot together does not change the leg."""
    pelvis = kinematics.body_id("pelvis")
    foot = kinematics.body_id(FEET["left"])
    kinematics.set_configuration(posture)
    target = kinematics.point(foot, np.zeros(3), pelvis)
    here = legs.solve("left", np.zeros(3), np.eye(3), target, 0.0)
    rotation = yaw_matrix(1.0)
    offset = np.array([2.0, -1.0, 0.0])
    there = legs.solve("left", offset, rotation, offset + rotation @ target, 1.0)
    np.testing.assert_allclose(here, there, atol=1e-6)
