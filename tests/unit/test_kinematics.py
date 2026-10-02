"""The kinematic model must agree with the simulation it stands in for."""

from __future__ import annotations

import mujoco
import numpy as np
import pytest

from humanoid_teleop.kinematics.robot_model import KinematicModel
from humanoid_teleop.simulation.mujoco_sim import MujocoSimulation

HAND_OFFSET = np.array([0.06, 0.0, 0.0])


def test_forward_kinematics_match_the_simulation(
    kinematics: KinematicModel, sim: MujocoSimulation
) -> None:
    rng = np.random.default_rng(2)
    robot = sim.robot
    q = rng.uniform(robot.position_lower, robot.position_upper)
    tilt = np.array([np.cos(0.2), 0.1, np.sin(0.2), 0.0])
    tilt /= np.linalg.norm(tilt)
    sim.reset(q)
    sim.place_base(np.array([0.3, -0.2, 1.5]), tilt)
    kinematics.set_configuration(q, tilt)
    torso = kinematics.body_id("torso_link")
    hand = kinematics.body_id("left_wrist_yaw_link")
    data = sim.data
    expected = data.xmat[torso].reshape(3, 3).T @ (data.xpos[hand] - data.xpos[torso])
    np.testing.assert_allclose(kinematics.point(hand, np.zeros(3), torso), expected, atol=1e-9)


def test_point_jacobian_matches_finite_differences(
    kinematics: KinematicModel, posture: np.ndarray
) -> None:
    robot = kinematics.robot
    arm = np.array(
        [
            robot.joint_index(n)
            for n in robot.joint_names
            if n.startswith("left_") and any(p in n for p in ("shoulder", "elbow", "wrist"))
        ]
    )
    torso = kinematics.body_id("torso_link")
    hand = kinematics.body_id("left_wrist_yaw_link")
    q = posture.copy()
    q[arm] += 0.3
    kinematics.set_configuration(q)
    jacobian = kinematics.point_jacobian(hand, HAND_OFFSET, torso, arm)
    numeric = np.zeros_like(jacobian)
    eps = 1e-6
    for column, joint in enumerate(arm):
        shifted = q.copy()
        shifted[joint] += eps
        kinematics.set_configuration(shifted)
        plus = kinematics.point(hand, HAND_OFFSET, torso)
        shifted[joint] -= 2 * eps
        kinematics.set_configuration(shifted)
        minus = kinematics.point(hand, HAND_OFFSET, torso)
        numeric[:, column] = (plus - minus) / (2 * eps)
    np.testing.assert_allclose(jacobian, numeric, atol=1e-6)


def test_gravity_torques_match_the_engine_for_the_upper_body(
    kinematics: KinematicModel, sim: MujocoSimulation, posture: np.ndarray
) -> None:
    sim.reset(posture)
    sim.place_base(np.array([0.0, 0.0, 3.0]))  # in the air: no contact forces
    mujoco.mj_forward(sim.model, sim.data)
    robot = sim.robot
    kinematics.set_configuration(posture)
    ours = kinematics.gravity_torques()
    engine = sim.data.qfrc_bias[robot.dof_indices]
    upper = [
        i
        for i, n in enumerate(robot.joint_names)
        if any(p in n for p in ("waist", "shoulder", "elbow", "wrist"))
    ]
    np.testing.assert_allclose(ours[upper], engine[upper], atol=1e-9)
    assert np.abs(ours[robot.joint_index("left_shoulder_pitch_joint")]) > 0.1


def test_collision_corners_bound_the_body(kinematics: KinematicModel, posture: np.ndarray) -> None:
    kinematics.set_configuration(posture)
    torso = kinematics.body_id("torso_link")
    corners = kinematics.collision_corners(kinematics.body_id("left_hip_roll_link"), torso)
    assert corners.shape[1] == 3 and len(corners) % 8 == 0
    assert corners[:, 1].min() > 0.0  # the left hip is on the left
    assert corners[:, 2].max() < 0.0  # below the torso origin
    with pytest.raises(Exception, match="no body"):
        kinematics.body_id("tail")
