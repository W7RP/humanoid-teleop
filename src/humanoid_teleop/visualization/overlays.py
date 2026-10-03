"""Debug markers drawn into the 3D scene: support polygon, COM, DCM and CoP.

Markers are visual-only geoms appended to the renderer's scene after it is
built from the simulation, so they never take part in physics.
"""

from __future__ import annotations

import mujoco
import numpy as np

from humanoid_teleop.common.math import FloatArray
from humanoid_teleop.control.balance import BalanceAssessment, CopCommand

# RGBA colours, shared with the 2D balance view.
COM_COLOR = (0.2, 0.85, 0.3, 1.0)
DCM_COLOR = (1.0, 0.55, 0.1, 1.0)
COP_COLOR = (0.25, 0.55, 1.0, 1.0)
SUPPORT_COLOR = (1.0, 1.0, 1.0, 0.9)
POINT_COLOR = (1.0, 0.2, 0.6, 0.9)
POINT_RAY_LENGTH = 1.5  # m beyond the hand

_MARKER_RADIUS = 0.015  # m
_LINE_WIDTH = 0.004  # m
_LIFT = 0.003  # m above the floor, so markers are not hidden by it


def _add_geom(scene: mujoco.MjvScene) -> mujoco.MjvGeom | None:
    if scene.ngeom >= scene.maxgeom:
        return None
    geom = scene.geoms[scene.ngeom]
    scene.ngeom += 1
    return geom


def _sphere(scene: mujoco.MjvScene, xy: FloatArray, rgba: tuple[float, ...]) -> None:
    geom = _add_geom(scene)
    if geom is None:
        return
    mujoco.mjv_initGeom(
        geom,
        mujoco.mjtGeom.mjGEOM_SPHERE,
        np.array([_MARKER_RADIUS, 0.0, 0.0]),
        np.array([xy[0], xy[1], _LIFT]),
        np.eye(3).flatten(),
        np.array(rgba, dtype=np.float32),
    )


def _line(scene: mujoco.MjvScene, a: FloatArray, b: FloatArray, rgba: tuple[float, ...]) -> None:
    geom = _add_geom(scene)
    if geom is None:
        return
    mujoco.mjv_initGeom(
        geom,
        mujoco.mjtGeom.mjGEOM_CAPSULE,
        np.zeros(3),
        np.zeros(3),
        np.eye(3).flatten(),
        np.array(rgba, dtype=np.float32),
    )
    mujoco.mjv_connector(
        geom,
        mujoco.mjtGeom.mjGEOM_CAPSULE,
        _LINE_WIDTH,
        np.array([a[0], a[1], _LIFT]),
        np.array([b[0], b[1], _LIFT]),
    )


def add_pointing_ray(scene: mujoco.MjvScene, shoulder: FloatArray, hand: FloatArray) -> None:
    """A thin line continuing the robot's arm from the hand, where it points."""
    direction = hand - shoulder
    norm = float(np.linalg.norm(direction))
    if norm < 1e-6:
        return
    end = hand + POINT_RAY_LENGTH * direction / norm
    geom = _add_geom(scene)
    if geom is None:
        return
    mujoco.mjv_initGeom(
        geom,
        mujoco.mjtGeom.mjGEOM_CAPSULE,
        np.zeros(3),
        np.zeros(3),
        np.eye(3).flatten(),
        np.array(POINT_COLOR, dtype=np.float32),
    )
    mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, _LINE_WIDTH, hand, end)


def add_balance_markers(
    scene: mujoco.MjvScene, balance: BalanceAssessment, cop: CopCommand | None
) -> None:
    polygon = balance.support_polygon
    for i in range(len(polygon)):
        _line(scene, polygon[i], polygon[(i + 1) % len(polygon)], SUPPORT_COLOR)
    _sphere(scene, balance.com[:2], COM_COLOR)
    _sphere(scene, balance.dcm, DCM_COLOR)
    if cop is not None:
        _sphere(scene, cop.applied, COP_COLOR)
