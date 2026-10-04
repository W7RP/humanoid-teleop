"""Shared fixtures. No test needs a webcam or a display server."""

from __future__ import annotations

import dataclasses
import os
from pathlib import Path

# Qt widgets render without a display; must be set before PySide6 is imported.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import mujoco
import numpy as np
import pytest

from humanoid_teleop.common.config import AppConfig, load_config
from humanoid_teleop.control.controller import standing_posture
from humanoid_teleop.kinematics.robot_model import KinematicModel
from humanoid_teleop.simulation.environment import build_world
from humanoid_teleop.simulation.mujoco_sim import MujocoSimulation
from humanoid_teleop.simulation.robot import describe_robot


@pytest.fixture(scope="session")
def config() -> AppConfig:
    return load_config()


@pytest.fixture(scope="session")
def world_model(config: AppConfig) -> mujoco.MjModel:
    """Compiled once per test session; tests must not modify it."""
    return build_world(config.simulation, config.scene, config.viewer, config.head_camera)


@pytest.fixture
def sim(world_model: mujoco.MjModel, config: AppConfig) -> MujocoSimulation:
    return MujocoSimulation(world_model, config.simulation, config.robot)


MEDIA = Path(__file__).parent / "fixtures" / "media"


@pytest.fixture(scope="session")
def media() -> Path:
    """Short licensed test clips; see tests/fixtures/media/README.md."""
    return MEDIA


@pytest.fixture(scope="session")
def file_config(config: AppConfig) -> AppConfig:
    """Config that plays video files once instead of looping them."""
    perception = dataclasses.replace(config.perception, loop_files=False)
    return dataclasses.replace(config, perception=perception)


@pytest.fixture(scope="session")
def mediapipe_config(file_config: AppConfig) -> AppConfig:
    if not file_config.perception.model_path.is_file():
        pytest.skip("pose model not downloaded (python -m humanoid_teleop fetch-models)")
    return file_config


@pytest.fixture
def kinematics(world_model: mujoco.MjModel) -> KinematicModel:
    return KinematicModel(world_model, describe_robot(world_model))


@pytest.fixture(scope="session")
def posture(world_model: mujoco.MjModel, config: AppConfig) -> np.ndarray:
    robot = describe_robot(world_model)
    return standing_posture(
        config.control, robot, np.array(world_model.key_qpos[0][robot.qpos_indices])
    )
