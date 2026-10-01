"""Balance math on synthetic states: no simulator involved."""

from __future__ import annotations

import math

import numpy as np
import pytest

from humanoid_teleop.common.config import BalanceConfig
from humanoid_teleop.common.types import FootState, RobotState
from humanoid_teleop.control.balance import (
    AnkleJoints,
    BalanceStatus,
    RecoveryTracker,
    StandingBalanceController,
    assess_balance,
)

G = 9.81
CONFIG = BalanceConfig(
    dcm_gain=3.0,
    support_margin=0.01,
    min_com_height=0.3,
    stable_dcm_error=0.02,
    stable_com_speed=0.05,
)
# Foot contact corners relative to the ankle: the G1's sole spheres, made
# rectangular (the real toe is 1 cm wider) so centroids are exact.
CORNERS = np.array([[-0.05, 0.03], [-0.05, -0.03], [0.12, 0.03], [0.12, -0.03]])
ANKLES = (AnkleJoints(pitch=0, roll=1), AnkleJoints(pitch=2, roll=3))


def _foot(name: str, ankle_xy: tuple[float, float], force: float, yaw: float = 0.0) -> FootState:
    rot = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
    xy = np.asarray(ankle_xy) + CORNERS @ rot.T
    return FootState(
        name=name,
        position=np.array([*ankle_xy, 0.04]),
        yaw=yaw,
        contact_points=np.hstack([xy, np.zeros((4, 1))]),
        in_contact=force > 0.0,
        normal_force=force,
    )


def _state(
    com: tuple[float, float, float],
    com_velocity: tuple[float, float, float] = (0.0, 0.0, 0.0),
    forces: tuple[float, float] = (160.0, 160.0),
    yaw: float = 0.0,
) -> RobotState:
    zeros = np.zeros(4)
    return RobotState(
        time=0.0,
        base_position=np.array([0.0, 0.0, 0.78]),
        base_orientation=np.array([1.0, 0.0, 0.0, 0.0]),
        base_linear_velocity=np.zeros(3),
        base_angular_velocity=np.zeros(3),
        joint_positions=zeros,
        joint_velocities=zeros,
        joint_torque_commands=zeros,
        joint_torques=zeros,
        center_of_mass=np.array(com),
        center_of_mass_velocity=np.array(com_velocity),
        ground_reaction_force=np.array([0.0, 0.0, sum(forces)]),
        feet=(
            _foot("left", (0.0, 0.12), forces[0], yaw),
            _foot("right", (0.0, -0.12), forces[1], yaw),
        ),
    )


CENTER_X = 0.035  # centroid of the double-support polygon


def test_still_robot_over_its_support_is_stable() -> None:
    assessment = assess_balance(_state((CENTER_X, 0.0, 0.7)), CONFIG, G)
    assert assessment.status is BalanceStatus.STABLE
    np.testing.assert_allclose(assessment.support_center, [CENTER_X, 0.0], atol=1e-9)
    assert assessment.omega == pytest.approx(math.sqrt(G / 0.7))
    assert assessment.stability_margin == pytest.approx(0.085, abs=1e-3)


def test_dcm_is_com_plus_velocity_over_omega() -> None:
    assessment = assess_balance(_state((CENTER_X, 0.0, 0.7), (0.1, -0.05, 0.0)), CONFIG, G)
    omega = math.sqrt(G / 0.7)
    np.testing.assert_allclose(assessment.dcm, [CENTER_X + 0.1 / omega, -0.05 / omega])
    assert assessment.status is BalanceStatus.RECOVERING


def test_dcm_outside_the_polygon_is_falling() -> None:
    assessment = assess_balance(_state((CENTER_X, 0.0, 0.7), (0.5, 0.0, 0.0)), CONFIG, G)
    assert assessment.stability_margin < 0.0
    assert assessment.status is BalanceStatus.FALLING


def test_no_foot_contact_is_falling() -> None:
    assessment = assess_balance(_state((0.0, 0.0, 0.7), forces=(0.0, 0.0)), CONFIG, G)
    assert assessment.status is BalanceStatus.FALLING
    assert len(assessment.support_polygon) == 0


def test_single_support_uses_one_foot() -> None:
    assessment = assess_balance(_state((CENTER_X, 0.12, 0.7), forces=(320.0, 0.0)), CONFIG, G)
    np.testing.assert_allclose(assessment.support_center, [CENTER_X, 0.12], atol=1e-3)
    assert assessment.feet_in_contact == (True, False)


def _command(state: RobotState):  # type: ignore[no-untyped-def]
    controller = StandingBalanceController(CONFIG, ANKLES, num_joints=4)
    return controller.command(state, assess_balance(state, CONFIG, G))


def test_balanced_robot_holds_the_cop_at_the_centre() -> None:
    cop = _command(_state((CENTER_X, 0.0, 0.7)))
    np.testing.assert_allclose(cop.applied, [CENTER_X, 0.0], atol=1e-9)
    assert not cop.saturated
    # CoP 3.5 cm ahead of each ankle: tau_pitch = F d = 160 * 0.035.
    np.testing.assert_allclose(cop.ankle_torques, [5.6, 0.0, 5.6, 0.0], atol=1e-9)


def test_forward_dcm_moves_the_cop_ahead_of_it() -> None:
    state = _state((CENTER_X, 0.0, 0.7), (0.1, 0.0, 0.0))
    cop = _command(state)
    dcm = assess_balance(state, CONFIG, G).dcm
    assert cop.applied[0] > dcm[0] > CENTER_X
    assert cop.ankle_torques[0] > 5.6  # more toe pressure


def test_leftward_dcm_rolls_the_ankles_negative() -> None:
    cop = _command(_state((CENTER_X, 0.0, 0.7), (0.0, 0.05, 0.0)))
    assert cop.applied[1] > 0.0
    assert cop.ankle_torques[1] < 0.0
    assert cop.ankle_torques[3] < 0.0


def test_cop_saturates_at_the_shrunk_polygon_edge() -> None:
    cop = _command(_state((CENTER_X, 0.0, 0.7), (1.0, 0.0, 0.0)))
    assert cop.saturated
    assert cop.applied[0] == pytest.approx(0.12 - CONFIG.support_margin)


def test_yawed_feet_turn_the_torque_into_the_foot_frame() -> None:
    yaw = math.pi / 2  # feet point along +y, so the support centre is 3.5 cm along +y
    state = _state((0.0, CENTER_X, 0.7), forces=(160.0, 160.0), yaw=yaw)
    assessment = assess_balance(state, CONFIG, G)
    controller = StandingBalanceController(CONFIG, ANKLES, num_joints=4)
    cop = controller.command(state, assessment)
    # The same 3.5 cm forward CoP offset as unyawed: pure ankle pitch torque.
    np.testing.assert_allclose(cop.ankle_torques[[0, 2]], [5.6, 5.6], atol=1e-6)
    np.testing.assert_allclose(cop.ankle_torques[[1, 3]], [0.0, 0.0], atol=1e-6)


def test_recovery_tracker_times_a_disturbance() -> None:
    tracker = RecoveryTracker()
    tracker.update(1.0, BalanceStatus.STABLE)
    tracker.update(1.1, BalanceStatus.RECOVERING)
    tracker.update(1.5, BalanceStatus.RECOVERING)
    assert tracker.disturbed
    tracker.update(2.3, BalanceStatus.STABLE)
    assert tracker.last_recovery_time == pytest.approx(1.2)
    assert not tracker.disturbed


def test_recovery_tracker_ignores_settling_before_first_stable() -> None:
    tracker = RecoveryTracker()
    tracker.update(0.0, BalanceStatus.RECOVERING)
    tracker.update(0.03, BalanceStatus.STABLE)
    assert tracker.last_recovery_time is None
