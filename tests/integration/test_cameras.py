"""The head camera and the scene it looks at (no OpenGL needed: poses only)."""

from __future__ import annotations

import math

import mujoco
import numpy as np
import pytest

from humanoid_teleop.common.config import AppConfig
from humanoid_teleop.simulation.environment import HEAD_CAMERA
from humanoid_teleop.simulation.mujoco_sim import MujocoSimulation


def _camera_pose(sim: MujocoSimulation) -> tuple[np.ndarray, np.ndarray]:
    """World position and viewing direction of the head camera."""
    camera = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_CAMERA, HEAD_CAMERA)
    mujoco.mj_forward(sim.model, sim.data)
    rotation = sim.data.cam_xmat[camera].reshape(3, 3)
    return sim.data.cam_xpos[camera].copy(), -rotation[:, 2]  # cameras look along -z


def test_head_camera_sits_in_the_face_looking_ahead_and_down(
    sim: MujocoSimulation, config: AppConfig
) -> None:
    position, direction = _camera_pose(sim)
    assert position[2] == pytest.approx(1.23, abs=0.02)  # eye height of the 1.32 m robot
    assert position[0] > 0.05  # in front of the head, not inside it
    pitch = math.degrees(math.asin(-direction[2]))
    assert pitch == pytest.approx(config.head_camera.pitch_deg, abs=1.0)
    assert direction[1] == pytest.approx(0.0, abs=1e-6)


def test_head_camera_turns_with_the_waist(sim: MujocoSimulation) -> None:
    """The G1 has no neck: looking around (waist yaw) turns what the robot sees."""
    waist = sim.robot.qpos_indices[sim.robot.joint_index("waist_yaw_joint")]
    sim.data.qpos[waist] = 0.5
    _, direction = _camera_pose(sim)
    assert math.atan2(direction[1], direction[0]) == pytest.approx(0.5, abs=0.01)


def test_props_are_static_obstacles(sim: MujocoSimulation, config: AppConfig) -> None:
    for prop in config.scene.props:
        geom = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_GEOM, f"prop_{prop.name}")
        assert geom >= 0, prop.name
        assert sim.model.geom_bodyid[geom] == 0  # the world body: never moves
        assert sim.model.geom_contype[geom] & sim.model.geom_conaffinity[geom]
    # The corridor straight ahead of the start is clear for the walking tests.
    for prop in config.scene.props:
        # Horizontal reach: a box's half diagonal, a cylinder's or sphere's radius.
        reach = math.hypot(*prop.size[:2]) if prop.shape == "box" else prop.size[0]
        assert abs(prop.position[1]) - reach > 0.6, prop.name
