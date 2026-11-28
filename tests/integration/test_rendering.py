"""Offscreen rendering. Skipped when the host cannot provide an OpenGL context."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import cv2
import mujoco
import numpy as np
import pytest

from humanoid_teleop.__main__ import main
from humanoid_teleop.app.session import SimulationSession
from humanoid_teleop.common.config import AppConfig
from humanoid_teleop.common.errors import RenderingUnavailableError
from humanoid_teleop.simulation.environment import HEAD_CAMERA
from humanoid_teleop.simulation.mujoco_sim import MujocoSimulation
from humanoid_teleop.visualization.cameras import (
    OffscreenRenderer,
    first_person_camera,
    third_person_camera,
)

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


def test_robot_sees_its_own_hand_when_it_reaches_forward(
    renderer: OffscreenRenderer, sim: MujocoSimulation
) -> None:
    camera = first_person_camera(sim.model, HEAD_CAMERA)
    arms_down = renderer.render(sim.data, camera).astype(float)
    shoulder = sim.robot.qpos_indices[sim.robot.joint_index("right_shoulder_pitch_joint")]
    sim.data.qpos[shoulder] = -1.3  # arm raised forward
    mujoco.mj_forward(sim.model, sim.data)
    reaching = renderer.render(sim.data, camera).astype(float)
    changed = np.abs(reaching - arms_down).max(axis=2) > 30
    assert changed.mean() > 0.03  # the hand fills part of the view
    # It enters from below, on the robot's right: the image's lower right.
    rows, cols = np.nonzero(changed)
    assert rows.mean() > HEIGHT / 2 and cols.mean() > WIDTH / 2


def test_session_renders_both_views_at_their_configured_sizes(config: AppConfig) -> None:
    def factory(model: mujoco.MjModel, width: int, height: int) -> OffscreenRenderer:
        return OffscreenRenderer(model, width, height, shadows=False, reflections=False)

    try:
        session = SimulationSession(config, renderer_factory=factory)
    except RenderingUnavailableError as exc:
        pytest.skip(str(exc))
    try:
        third = session.render_third_person()
        first = session.render_first_person()
        full = session.render_first_person(full_size=True)
        assert third is not None and first is not None and full is not None
        assert third.shape == (config.viewer.height, config.viewer.width, 3)
        assert first.shape == (config.head_camera.height, config.head_camera.width, 3)
        assert full.shape == third.shape
        assert not np.array_equal(third, full)  # a different camera
    finally:
        session.close()


def test_render_writes_one_frame_per_period_at_the_viewer_size(
    renderer: OffscreenRenderer, config: AppConfig, tmp_path: Path
) -> None:
    output = tmp_path / "clip.mp4"
    argv = ["render", "--teleop", "synthetic:wave", "--duration", "0.5", "--fps", "10"]
    assert main([*argv, "--start", "0.2", "--output", str(output)]) == 0

    video = cv2.VideoCapture(str(output))
    try:
        frames = []
        while (read := video.read())[0]:
            frames.append(read[1])
    finally:
        video.release()
    assert len(frames) == 5
    assert frames[0].shape == (config.viewer.height, config.viewer.width, 3)
    assert not np.array_equal(frames[0], frames[-1])  # the robot's arm moved


def test_session_without_a_renderer_has_no_views(config: AppConfig) -> None:
    session = SimulationSession(config)
    assert session.render_first_person() is None
    assert session.render_third_person() is None
    session.close()
