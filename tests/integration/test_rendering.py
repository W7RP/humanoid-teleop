"""Offscreen rendering. Skipped when the host cannot provide an OpenGL context."""

from __future__ import annotations

from collections.abc import Iterator

import mujoco
import numpy as np
import pytest

from humanoid_teleop.common.config import AppConfig
from humanoid_teleop.common.errors import RenderingUnavailableError
from humanoid_teleop.simulation.mujoco_sim import MujocoSimulation
from humanoid_teleop.visualization.cameras import OffscreenRenderer, third_person_camera

pytestmark = pytest.mark.rendering

WIDTH, HEIGHT = 320, 240


@pytest.fixture
def renderer(world_model: mujoco.MjModel) -> Iterator[OffscreenRenderer]:
    try:
        renderer = OffscreenRenderer(world_model, WIDTH, HEIGHT)
    except RenderingUnavailableError as exc:
        pytest.skip(str(exc))
    yield renderer
    renderer.close()


def test_third_person_view_renders_the_scene(
    renderer: OffscreenRenderer, sim: MujocoSimulation, config: AppConfig
) -> None:
    camera = third_person_camera(sim.model, config.third_person_camera)
    image = renderer.render(sim.data, camera)
    assert image.shape == (HEIGHT, WIDTH, 3)
    assert image.dtype == np.uint8
    assert image.std() > 10.0  # not a blank frame


def test_third_person_camera_follows_the_robot(
    renderer: OffscreenRenderer, sim: MujocoSimulation, config: AppConfig
) -> None:
    camera = third_person_camera(sim.model, config.third_person_camera)
    renderer.render(sim.data, camera)
    before = np.array(renderer.scene.camera[0].pos)
    sim.place_base(np.array([4.0, -2.0, 0.79]))
    renderer.render(sim.data, camera)
    after = np.array(renderer.scene.camera[0].pos)
    np.testing.assert_allclose(after - before, [4.0, -2.0, 0.0], atol=0.05)


def test_rendering_does_not_change_physics_state(
    renderer: OffscreenRenderer, sim: MujocoSimulation, config: AppConfig
) -> None:
    camera = third_person_camera(sim.model, config.third_person_camera)
    sim.step(100)
    qpos = sim.data.qpos.copy()
    renderer.render(sim.data, camera)
    np.testing.assert_array_equal(sim.data.qpos, qpos)
