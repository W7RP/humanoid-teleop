from __future__ import annotations

import numpy as np
import pytest

from humanoid_teleop.common.config import AppConfig
from humanoid_teleop.common.types import FootState
from humanoid_teleop.kinematics.robot_model import KinematicModel
from humanoid_teleop.locomotion.wrench import contact_generalized_forces, distribute
from humanoid_teleop.simulation.mujoco_sim import MujocoSimulation


def _foot(name: str, y: float) -> FootState:
    corners = np.array([[x, y + dy, 0.0] for x in (-0.05, 0.12) for dy in (-0.03, 0.03)])
    return FootState(name, np.array([0.0, y, 0.03]), 0.0, corners, True, 160.0)


FORCE = np.array([0.0, 0.0, 330.0])


def test_single_support_puts_the_whole_force_at_the_clamped_cop() -> None:
    left = _foot("left", 0.12)
    wrenches = distribute(
        np.array([0.3, 0.12]),
        [left],
        FORCE,
        center_offset=np.zeros(2),
        margin=0.01,
        sole_depth=0.03,
    )
    np.testing.assert_allclose(wrenches["left"].force, FORCE)
    np.testing.assert_allclose(wrenches["left"].cop, [0.11, 0.12])  # clamped onto the toe
    assert wrenches["left"].moment[2] == 0.0


def test_double_support_splits_the_weight_and_reproduces_the_cop() -> None:
    feet = [_foot("left", 0.12), _foot("right", -0.12)]
    cop = np.array([0.02, 0.06])  # a quarter of the way from the left foot
    wrenches = distribute(cop, feet, FORCE, center_offset=np.zeros(2), margin=0.0, sole_depth=0.03)
    assert wrenches["left"].force[2] == pytest.approx(0.75 * FORCE[2])
    total = sum(w.force for w in wrenches.values())
    np.testing.assert_allclose(total, FORCE)
    weighted = sum(w.cop * w.force[2] for w in wrenches.values()) / FORCE[2]
    np.testing.assert_allclose(weighted, cop)


def test_weight_carried_under_the_com_leaves_the_floating_base_balanced(
    sim: MujocoSimulation, kinematics: KinematicModel, config: AppConfig
) -> None:
    """Statics: with the CoP under the COM, g(q) - J^T lambda has no base rows left."""
    state = sim.state()
    weight = np.array([0.0, 0.0, sim.robot.total_mass * -config.simulation.gravity[2]])
    wrenches = distribute(
        state.center_of_mass[:2],
        state.feet,
        weight,
        center_offset=np.zeros(2),
        margin=0.0,
        sole_depth=0.035,
    )
    bodies = {foot.name: kinematics.body_id(f"{foot.name}_ankle_roll_link") for foot in state.feet}
    residual = contact_generalized_forces(
        kinematics, state.joint_positions, state.base_orientation, wrenches, bodies
    )
    np.testing.assert_allclose(residual[:3], 0.0, atol=1e-6)  # force
    np.testing.assert_allclose(residual[3:6], 0.0, atol=1e-6)  # moment
