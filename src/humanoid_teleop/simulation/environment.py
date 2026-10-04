"""World composition: the robot plus ground, lighting and physics options."""

from __future__ import annotations

import mujoco

from humanoid_teleop.common.config import SceneConfig, SimulationConfig, ViewerConfig
from humanoid_teleop.common.errors import ModelError
from humanoid_teleop.simulation.robot import load_robot_spec

FLOOR_GEOM = "floor"
# Plane geoms take (half-x, half-y, grid spacing); the spacing only affects rendering.
_FLOOR_GRID_SPACING = 0.05
# MuJoCo's default torsional and rolling friction coefficients; only sliding
# friction is configurable.
_TORSIONAL_FRICTION = 0.005
_ROLLING_FRICTION = 0.0001


def build_world_spec(
    sim: SimulationConfig, scene: SceneConfig, viewer: ViewerConfig
) -> mujoco.MjSpec:
    """Compose the robot with a flat floor and apply configured physics options."""
    spec = load_robot_spec(sim.model_path, sim.joint_limit_time_constant)

    spec.option.timestep = sim.timestep
    spec.option.gravity = list(sim.gravity)

    # Offscreen framebuffer must be at least as large as any rendered view.
    spec.visual.global_.offwidth = max(spec.visual.global_.offwidth, viewer.width)
    spec.visual.global_.offheight = max(spec.visual.global_.offheight, viewer.height)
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
    return spec


def build_world(sim: SimulationConfig, scene: SceneConfig, viewer: ViewerConfig) -> mujoco.MjModel:
    spec = build_world_spec(sim, scene, viewer)
    try:
        return spec.compile()
    except ValueError as exc:
        raise ModelError(f"failed to compile world model: {exc}") from exc
