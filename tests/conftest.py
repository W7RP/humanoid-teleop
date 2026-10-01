"""Shared fixtures. No test needs a webcam or a display server."""

from __future__ import annotations

import os

# Qt widgets render without a display; must be set before PySide6 is imported.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import mujoco
import pytest

from humanoid_teleop.common.config import AppConfig, load_config
from humanoid_teleop.simulation.environment import build_world
from humanoid_teleop.simulation.mujoco_sim import MujocoSimulation


@pytest.fixture(scope="session")
def config() -> AppConfig:
    return load_config()


@pytest.fixture(scope="session")
def world_model(config: AppConfig) -> mujoco.MjModel:
    """Compiled once per test session; tests must not modify it."""
    return build_world(config.simulation, config.scene, config.viewer)


@pytest.fixture
def sim(world_model: mujoco.MjModel, config: AppConfig) -> MujocoSimulation:
    return MujocoSimulation(world_model, config.simulation, config.robot)
