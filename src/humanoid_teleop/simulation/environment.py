"""World composition: the robot plus ground, lighting, cameras and physics options."""

from __future__ import annotations

import math

import mujoco
import numpy as np

from humanoid_teleop.common.config import (
    HeadCameraConfig,
    PropConfig,
    SceneConfig,
    SimulationConfig,
    ViewerConfig,
)
from humanoid_teleop.common.errors import ModelError
from humanoid_teleop.simulation.robot import load_robot_spec

FLOOR_GEOM = "floor"
HEAD_CAMERA = "head_camera"
# Plane geoms take (half-x, half-y, grid spacing); the spacing only affects rendering.
_FLOOR_GRID_SPACING = 0.05
# MuJoCo's default torsional and rolling friction coefficients; only sliding
# friction is configurable.
_TORSIONAL_FRICTION = 0.005
_ROLLING_FRICTION = 0.0001


def build_world_spec(
    sim: SimulationConfig, scene: SceneConfig, viewer: ViewerConfig, head: HeadCameraConfig
) -> mujoco.MjSpec:
    """Compose the robot with a flat floor, a head camera and the physics options."""
    spec = load_robot_spec(sim.model_path, sim.joint_limit_time_constant)

    spec.option.timestep = sim.timestep
    spec.option.gravity = list(sim.gravity)

    # Offscreen framebuffer must be at least as large as any rendered view.
    spec.visual.global_.offwidth = max(spec.visual.global_.offwidth, viewer.width, head.width)
    spec.visual.global_.offheight = max(spec.visual.global_.offheight, viewer.height, head.height)
    spec.visual.headlight.diffuse = [0.6, 0.6, 0.6]
    spec.visual.headlight.ambient = [0.15, 0.15, 0.15]

    spec.add_texture(
        name="skybox",
        type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
        rgb1=[0.3, 0.5, 0.7],
        rgb2=[0.0, 0.0, 0.0],
        width=512,
        height=3072,
    )
    spec.add_texture(
        name="floor_grid",
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
        mark=mujoco.mjtMark.mjMARK_EDGE,
        rgb1=[0.2, 0.3, 0.4],
        rgb2=[0.1, 0.2, 0.3],
        markrgb=[0.8, 0.8, 0.8],
        width=300,
        height=300,
    )
    material = spec.add_material(
        name="floor_grid", texrepeat=[5, 5], texuniform=True, reflectance=0.2
    )
    material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "floor_grid"

    # MuJoCo takes a contact's friction from the geom with the higher priority.
    # The G1's foot spheres carry priority 1 (friction 0.6), so the floor must
    # outrank them for the configured friction to govern foot contacts.
    robot_priority = max((geom.priority for geom in spec.geoms), default=0)
    spec.worldbody.add_geom(
        name=FLOOR_GEOM,
        priority=robot_priority + 1,
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[scene.floor_size, scene.floor_size, _FLOOR_GRID_SPACING],
        material="floor_grid",
        friction=[scene.floor_friction, _TORSIONAL_FRICTION, _ROLLING_FRICTION],
    )
    for prop in scene.props:
        _add_prop(spec, prop, scene.floor_friction)
    _add_head_camera(spec, head)
    return spec


_PROP_GEOMS = {
    "box": mujoco.mjtGeom.mjGEOM_BOX,
    "cylinder": mujoco.mjtGeom.mjGEOM_CYLINDER,
    "sphere": mujoco.mjtGeom.mjGEOM_SPHERE,
}


def _add_prop(spec: mujoco.MjSpec, prop: PropConfig, friction: float) -> None:
    """A static geom in the world body: it collides but never moves."""
    size = [*prop.size, 0.0, 0.0][:3]
    half_yaw = math.radians(prop.yaw_deg) / 2.0
    spec.worldbody.add_geom(
        name=f"prop_{prop.name}",
        type=_PROP_GEOMS[prop.shape],
        size=size,
        pos=list(prop.position),
        quat=[math.cos(half_yaw), 0.0, 0.0, math.sin(half_yaw)],
        rgba=list(prop.rgba),
        friction=[friction, _TORSIONAL_FRICTION, _ROLLING_FRICTION],
    )


def _add_head_camera(spec: mujoco.MjSpec, head: HeadCameraConfig) -> None:
    """A camera fixed to the head body, looking along its +x, tilted down.

    MuJoCo cameras look along their -z with +y up, so the camera's x axis is
    the body's -y (image right) and its y axis is "up" tilted forward.
    """
    body = spec.body(head.body)
    if body is None:
        raise ModelError(f"head camera body {head.body!r} not found")
    pitch = math.radians(head.pitch_deg)
    right = np.array([0.0, -1.0, 0.0])
    up = np.array([math.sin(pitch), 0.0, math.cos(pitch)])
    backward = np.cross(right, up)  # camera z: opposite to where it looks
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, np.column_stack([right, up, backward]).flatten())
    body.add_camera(name=HEAD_CAMERA, pos=list(head.position), quat=quat, fovy=head.fovy_deg)


def build_world(
    sim: SimulationConfig, scene: SceneConfig, viewer: ViewerConfig, head: HeadCameraConfig
) -> mujoco.MjModel:
    spec = build_world_spec(sim, scene, viewer, head)
    try:
        return spec.compile()
    except ValueError as exc:
        raise ModelError(f"failed to compile world model: {exc}") from exc
