"""Contact wrench distribution: from a desired centre of pressure to joint torques.

Standing balance moves the CoP within one foot through ankle torques
(``control/balance.py``). Walking needs more: in double support the CoP moves between
the feet by shifting weight, which only the legs together can do. Here every
stance foot gets a desired ground wrench, and the joint torques that make the
feet press that way are

    tau = g(q) - J_feet^T lambda

with g the generalized gravity (from the measured posture and base
orientation) and lambda the stack of foot wrenches (force, moment at the
ankle, world frame).

Distribution, for a commanded CoP p and the linear-inverted-pendulum force
F = m (c_dd_x, c_dd_y, g):

* single support: the stance foot carries F with its CoP at p (clamped inside
  the foot by a margin);
* double support: the weight splits by where p falls along the line between
  the two foot centres; what's left over shifts each foot's own CoP.

The moment about the vertical is left at zero: a CoP fixes only the tipping
moments, and asking the ankle to twist the foot made it spin on the ground.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from humanoid_teleop.common.math import FloatArray
from humanoid_teleop.common.types import FootState
from humanoid_teleop.kinematics.robot_model import KinematicModel


@dataclass(frozen=True)
class FootWrench:
    force: FloatArray  # (3,) world frame, ground on foot
    moment: FloatArray  # (3,) about the ankle (foot body origin)
    cop: FloatArray  # (2,) where this foot's pressure centre was placed


def foot_point(foot: FootState, offset: FloatArray) -> FloatArray:
    """A point given in the foot's heading frame (x forward), in world xy."""
    c, s = np.cos(foot.yaw), np.sin(foot.yaw)
    return np.asarray(
        foot.position[:2] + np.array([c * offset[0] - s * offset[1], s * offset[0] + c * offset[1]])
    )


def clamp_to_foot(point: FloatArray, foot: FootState, margin: float) -> FloatArray:
    """Clamp into the foot's contact rectangle (axis-aligned in world), shrunk by ``margin``."""
    lower = foot.contact_points[:, :2].min(axis=0) + margin
    upper = foot.contact_points[:, :2].max(axis=0) - margin
    return np.asarray(np.clip(point, lower, np.maximum(lower, upper)))


def distribute(
    cop: FloatArray,
    support: Sequence[FootState],
    force: FloatArray,
    *,
    center_offset: FloatArray,
    margin: float,
    sole_depth: float,
) -> dict[str, FootWrench]:
    """Desired wrench per stance foot; ``center_offset`` locates each foot's CoP centre."""
    if not support:
        return {}
    if len(support) == 1:
        shares = [(support[0], 1.0, clamp_to_foot(cop, support[0], margin))]
    else:
        a, b = (foot_point(f, center_offset) for f in support[:2])
        segment = b - a
        weight_b = float(np.clip(np.dot(cop - a, segment) / np.dot(segment, segment), 0.0, 1.0))
        residual = cop - (a + weight_b * segment)
        shares = [
            (foot, weight, clamp_to_foot(centre + residual, foot, margin))
            for foot, weight, centre in ((support[0], 1.0 - weight_b, a), (support[1], weight_b, b))
        ]
    wrenches = {}
    for foot, weight, foot_cop in shares:
        f = weight * force
        lever = np.array(
            [foot_cop[0] - foot.position[0], foot_cop[1] - foot.position[1], -sole_depth]
        )
        moment = np.cross(lever, f)
        moment[2] = 0.0
        wrenches[foot.name] = FootWrench(f, moment, foot_cop)
    return wrenches


def contact_generalized_forces(
    kinematics: KinematicModel,
    joint_positions: FloatArray,
    base_orientation: FloatArray,
    wrenches: dict[str, FootWrench],
    foot_bodies: dict[str, int],
) -> FloatArray:
    """g(q) - J^T lambda over all nv coordinates, the floating base's first.

    The base rows are what the wrenches leave unbalanced: zero when they
    carry the robot's weight with the CoP under the COM.
    """
    kinematics.set_configuration(joint_positions, base_orientation)
    generalized = kinematics.generalized_gravity()
    for side, wrench in wrenches.items():
        jacobian = kinematics.body_jacobian(foot_bodies[side])
        generalized -= jacobian.T @ np.concatenate([wrench.force, wrench.moment])
    return generalized


def contact_torques(
    kinematics: KinematicModel,
    joint_positions: FloatArray,
    base_orientation: FloatArray,
    wrenches: dict[str, FootWrench],
    foot_bodies: dict[str, int],
) -> FloatArray:
    """Joint torques g(q) - J^T lambda for the measured posture."""
    return kinematics.joint_rows(
        contact_generalized_forces(
            kinematics, joint_positions, base_orientation, wrenches, foot_bodies
        )
    )
