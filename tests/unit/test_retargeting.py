"""Retargeting geometry with synthetic operators of known pose."""

from __future__ import annotations

import dataclasses
import itertools
import math
from typing import Any

import numpy as np
import pytest

from humanoid_teleop.common.config import AppConfig
from humanoid_teleop.kinematics.robot_model import KinematicModel
from humanoid_teleop.motion.human_skeleton import HumanSkeleton
from humanoid_teleop.motion.normalization import build_skeleton
from humanoid_teleop.perception.pose_types import Landmark
from humanoid_teleop.perception.synthetic import SyntheticBodyPose, render_pose
from humanoid_teleop.retargeting.mappings import KeepOutBox, push_out
from humanoid_teleop.retargeting.retargeter import Retargeter
from humanoid_teleop.retargeting.upper_body import UpperBodyTeleop


@pytest.fixture
def teleop(kinematics: KinematicModel, config: AppConfig, posture: np.ndarray) -> UpperBodyTeleop:
    return UpperBodyTeleop(kinematics, config.retargeting, posture)


def _skeleton(config: AppConfig, **degrees: float) -> HumanSkeleton:
    radians: dict[str, Any] = {k: math.radians(v) for k, v in degrees.items()}
    skeleton = build_skeleton(
        render_pose(SyntheticBodyPose(**radians), config.synthetic, 0.0), config.skeleton, 0.5
    )
    assert skeleton is not None
    return skeleton


def _retargeter(config: AppConfig, teleop: UpperBodyTeleop) -> Retargeter:
    return Retargeter(config.retargeting, teleop.arms)


def test_arm_lengths_come_from_the_robot(teleop: UpperBodyTeleop) -> None:
    left = teleop.arms["left"]
    assert left.upper_arm_length == pytest.approx(0.185, abs=0.005)
    assert left.forearm_length == pytest.approx(0.244, abs=0.005)
    np.testing.assert_allclose(left.shoulder, [0.004, 0.141, 0.245], atol=0.002)


def test_arm_raised_sideways_points_the_robot_arm_sideways(
    config: AppConfig, teleop: UpperBodyTeleop
) -> None:
    goal = _retargeter(config, teleop).goal(_skeleton(config, left_shoulder_abduction=90.0))
    left = teleop.arms["left"]
    assert goal.left_arm is not None
    # The human arm is 0.56 m; the robot's hand lands at the robot's own reach.
    np.testing.assert_allclose(
        goal.left_arm.hand, left.shoulder + left.reach * np.array([0.0, 1.0, 0.0]), atol=1e-6
    )


def test_bent_elbow_maps_segment_by_segment(config: AppConfig, teleop: UpperBodyTeleop) -> None:
    goal = _retargeter(config, teleop).goal(
        _skeleton(config, right_shoulder_flexion=90.0, right_elbow_flexion=90.0)
    )
    right = teleop.arms["right"]
    assert goal.right_arm is not None
    # Upper arm forward, forearm bent upward.
    np.testing.assert_allclose(
        goal.right_arm.elbow,
        right.shoulder + np.array([right.upper_arm_length, 0.0, 0.0]),
        atol=1e-6,
    )
    np.testing.assert_allclose(
        goal.right_arm.hand,
        goal.right_arm.elbow + np.array([0.0, 0.0, right.forearm_length]),
        atol=1e-6,
    )


def test_hanging_arms_are_turned_outward_to_clear_the_hips(
    config: AppConfig, teleop: UpperBodyTeleop
) -> None:
    goal = _retargeter(config, teleop).goal(_skeleton(config))
    assert goal.left_arm is not None and goal.right_arm is not None
    for arm_goal, side, sign in ((goal.left_arm, "left", 1.0), (goal.right_arm, "right", -1.0)):
        arm = teleop.arms[side]
        direction = (arm_goal.hand - arm.shoulder) / arm.reach
        outward = math.degrees(math.atan2(sign * direction[1], -direction[2]))
        assert outward == pytest.approx(config.retargeting.neutral_abduction_deg, abs=0.5)


def test_unobservable_arm_gives_no_goal(config: AppConfig, teleop: UpperBodyTeleop) -> None:
    skeleton = _skeleton(config)
    confidence = skeleton.confidence.copy()
    confidence[Landmark.RIGHT_WRIST] = 0.0
    pose = render_pose(SyntheticBodyPose(), config.synthetic, 0.0)
    pose = dataclasses.replace(pose, confidence=confidence)
    hidden = build_skeleton(pose, config.skeleton, 0.5)
    assert hidden is not None
    goal = _retargeter(config, teleop).goal(hidden)
    assert goal.right_arm is None and goal.left_arm is not None


def test_looking_turns_the_waist_but_not_the_arms(
    config: AppConfig, teleop: UpperBodyTeleop
) -> None:
    retargeter = _retargeter(config, teleop)
    straight = retargeter.goal(_skeleton(config, left_shoulder_abduction=90.0))
    looking = retargeter.goal(_skeleton(config, left_shoulder_abduction=90.0, head_yaw=30.0))
    c = config.retargeting
    assert looking.waist_yaw == pytest.approx(math.radians(30.0 * c.head_yaw_to_waist_yaw))
    assert straight.left_arm is not None and looking.left_arm is not None
    # In the torso frame the goal turns back by the waist yaw, so in the world
    # (pelvis heading) the arm stays where the operator holds it.
    yaw = looking.waist_yaw
    assert yaw is not None
    rotation = np.array(
        [[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1]]
    )
    shoulder = teleop.arms["left"].shoulder
    np.testing.assert_allclose(
        rotation @ (looking.left_arm.hand - shoulder), straight.left_arm.hand - shoulder, atol=1e-9
    )


def test_waist_commands_are_limited(config: AppConfig, teleop: UpperBodyTeleop) -> None:
    goal = _retargeter(config, teleop).goal(_skeleton(config, head_yaw=89.0, torso_roll=40.0))
    c = config.retargeting
    assert goal.waist_yaw == pytest.approx(
        math.radians(min(89.0 * c.head_yaw_to_waist_yaw, c.max_waist_yaw_deg))
    )
    assert goal.waist_roll == pytest.approx(math.radians(c.max_waist_lean_deg))


def test_push_out_is_continuous_and_uses_the_box_exit() -> None:
    box = KeepOutBox("hip", np.array([-0.1, 0.0, -0.4]), np.array([0.1, 0.2, 0.0]), "side")
    path = [np.array([x, 0.15, -0.2]) for x in np.linspace(-0.3, 0.3, 61)]
    pushed = [push_out(p, [box], outward=1.0) for p in path]
    assert all(
        p[1] >= 0.2 - 1e-12 or not box.contains(q) for p, q in zip(pushed, path, strict=True)
    )
    steps = [np.linalg.norm(b - a) for a, b in itertools.pairwise(pushed)]
    assert max(steps) < 0.06  # no jump: at most the path step plus the clamp edge
    front = KeepOutBox("belly", np.array([-0.1, -0.1, 0.0]), np.array([0.15, 0.1, 0.3]), "front")
    np.testing.assert_allclose(
        push_out(np.array([0.0, 0.05, 0.1]), [front], 1.0), [0.15, 0.05, 0.1]
    )


def test_teleop_targets_only_the_upper_body(
    config: AppConfig, teleop: UpperBodyTeleop, kinematics: KinematicModel
) -> None:
    result = teleop.update(_skeleton(config, left_shoulder_abduction=90.0, head_yaw=20.0))
    names = kinematics.robot.joint_names
    driven = [
        name
        for name, target in zip(names, result.joint_targets, strict=True)
        if not np.isnan(target)
    ]
    assert all(any(p in n for p in ("waist", "shoulder", "elbow", "wrist")) for n in driven)
    assert {"waist_yaw_joint", "left_elbow_joint", "right_elbow_joint"} <= set(driven)
    assert not any(p in n for n in driven for p in ("hip", "knee", "ankle"))
    assert result.arms["left"].ik.reached
