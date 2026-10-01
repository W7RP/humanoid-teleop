"""The compiled robot must match what the control layers will assume about it."""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np
import pytest

from humanoid_teleop.common.config import AppConfig
from humanoid_teleop.common.errors import ModelError
from humanoid_teleop.common.types import RobotDescription
from humanoid_teleop.simulation.robot import describe_robot, load_robot_spec

EXPECTED_JOINTS = 29  # 6 per leg, 3 waist, 7 per arm
LIMIT_TC = 0.008


@pytest.fixture(scope="module")
def robot(world_model: mujoco.MjModel) -> RobotDescription:
    return describe_robot(world_model)


def test_robot_has_expected_kinematic_structure(robot: RobotDescription) -> None:
    assert robot.base_body == "pelvis"
    assert robot.num_joints == EXPECTED_JOINTS
    assert len(set(robot.joint_names)) == EXPECTED_JOINTS
    for side in ("left", "right"):
        for part in ("hip_pitch", "knee", "ankle_roll", "shoulder_pitch", "elbow", "wrist_yaw"):
            robot.joint_index(f"{side}_{part}_joint")


def test_mass_is_physically_plausible(robot: RobotDescription) -> None:
    # Unitree lists the G1 at ~35 kg; the model omits hands and battery details.
    assert 30.0 < robot.total_mass < 40.0


def test_joint_limits_are_ordered(robot: RobotDescription) -> None:
    assert np.all(robot.position_lower < robot.position_upper)


def test_actuators_are_direct_torque_motors(
    world_model: mujoco.MjModel, robot: RobotDescription
) -> None:
    assert world_model.nu == robot.num_joints
    for joint in robot.joints:
        a = joint.actuator_index
        assert world_model.actuator_gaintype[a] == mujoco.mjtGain.mjGAIN_FIXED
        assert world_model.actuator_gainprm[a, 0] == 1.0
        assert world_model.actuator_biastype[a] == mujoco.mjtBias.mjBIAS_NONE
        assert world_model.actuator_ctrllimited[a]
        np.testing.assert_array_equal(
            world_model.actuator_ctrlrange[a], [-joint.torque_limit, joint.torque_limit]
        )


def test_torque_limits_match_vendor_values(robot: RobotDescription) -> None:
    limits = dict(zip(robot.joint_names, robot.torque_limits, strict=True))
    assert limits["left_knee_joint"] == 139.0
    assert limits["left_hip_pitch_joint"] == 88.0
    assert limits["left_ankle_pitch_joint"] == 50.0
    assert limits["right_elbow_joint"] == 25.0
    assert limits["right_wrist_pitch_joint"] == 5.0


def test_joint_limits_use_the_configured_stiffness(
    world_model: mujoco.MjModel, robot: RobotDescription, config: AppConfig
) -> None:
    for joint in robot.joints:
        joint_id = mujoco.mj_name2id(world_model, mujoco.mjtObj.mjOBJ_JOINT, joint.name)
        np.testing.assert_array_equal(
            world_model.jnt_solref[joint_id], [config.simulation.joint_limit_time_constant, 1.0]
        )


def test_keyframe_controls_are_zeroed(world_model: mujoco.MjModel) -> None:
    np.testing.assert_array_equal(world_model.key_ctrl, 0.0)


def test_unknown_joint_raises(robot: RobotDescription) -> None:
    with pytest.raises(KeyError):
        robot.joint_index("tail_joint")


def test_missing_model_file_raises(tmp_path: Path) -> None:
    with pytest.raises(ModelError, match="failed to load"):
        load_robot_spec(tmp_path / "missing.xml", LIMIT_TC)


def test_fixed_base_model_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "arm.xml"
    path.write_text(
        """<mujoco><worldbody><body><joint name="j" range="-1 1" actuatorfrcrange="-1 1"/>
        <geom size="0.1"/></body></worldbody></mujoco>"""
    )
    with pytest.raises(ModelError, match="floating base"):
        load_robot_spec(path, LIMIT_TC)


def test_asymmetric_torque_range_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "bot.xml"
    path.write_text(
        """<mujoco><worldbody><body><freejoint/><geom size="0.1"/>
        <body><joint name="j" range="-1 1" actuatorfrcrange="-1 2"/><geom size="0.1"/></body>
        </body></worldbody></mujoco>"""
    )
    with pytest.raises(ModelError, match="symmetric"):
        load_robot_spec(path, LIMIT_TC)
