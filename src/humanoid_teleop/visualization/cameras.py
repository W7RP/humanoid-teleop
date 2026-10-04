"""Offscreen rendering of simulation views into RGB arrays.

Rendering is read-only with respect to physics: it consumes ``MjData`` and
never modifies it. Views are plain numpy images so any front end (Qt, files,
tests) can display them.
"""

from __future__ import annotations

from collections.abc import Callable

import mujoco
import numpy as np
from numpy.typing import NDArray

from humanoid_teleop.common.config import ThirdPersonCameraConfig
from humanoid_teleop.common.errors import ModelError, RenderingUnavailableError

RgbImage = NDArray[np.uint8]
# Builds a renderer for a model at a (width, height) in pixels.
RendererFactory = Callable[[mujoco.MjModel, int, int], "OffscreenRenderer"]


def third_person_camera(model: mujoco.MjModel, config: ThirdPersonCameraConfig) -> mujoco.MjvCamera:
    """A camera that follows ``config.body`` at a fixed distance and angle."""
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, config.body)
    if body_id < 0:
        raise ModelError(f"third-person camera target body {config.body!r} not found")
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    camera.trackbodyid = body_id
    camera.distance = config.distance
    camera.azimuth = config.azimuth
    camera.elevation = config.elevation
    return camera


def first_person_camera(model: mujoco.MjModel, name: str) -> mujoco.MjvCamera:
    """The model camera ``name`` (fixed to a robot body): what the robot sees."""
    camera_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, name)
    if camera_id < 0:
        raise ModelError(f"model has no camera {name!r}")
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FIXED
    camera.fixedcamid = camera_id
    return camera


class OffscreenRenderer:
    """Renders views of one model at a fixed resolution."""

    def __init__(
        self,
        model: mujoco.MjModel,
        width: int,
        height: int,
        shadows: bool = True,
        reflections: bool = True,
    ) -> None:
        try:
            self._renderer = mujoco.Renderer(model, height=height, width=width)
        except Exception as exc:  # GL context creation raises backend-specific types
            raise RenderingUnavailableError(
                f"could not create an OpenGL context for offscreen rendering: {exc}"
            ) from exc
        self._flags = {
            mujoco.mjtRndFlag.mjRND_SHADOW: shadows,
            mujoco.mjtRndFlag.mjRND_REFLECTION: reflections,
        }

    def render(
        self,
        data: mujoco.MjData,
        camera: mujoco.MjvCamera | str,
        decorate: Callable[[mujoco.MjvScene], None] | None = None,
    ) -> RgbImage:
        """Render one view; ``decorate`` may append visual-only geoms to the scene."""
        self._renderer.update_scene(data, camera=camera)
        for flag, enabled in self._flags.items():
            self._renderer.scene.flags[flag] = enabled
        if decorate is not None:
            decorate(self._renderer.scene)
        image: RgbImage = self._renderer.render()
        return image

    @property
    def scene(self) -> mujoco.MjvScene:
        return self._renderer.scene

    def close(self) -> None:
        self._renderer.close()
