"""Standing-balance scenarios on the full stack: physics, motors, controllers.

Force thresholds come from the push-recovery experiment (docs/experiments.md);
the forces used here sit about 10 N inside the measured limits.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from humanoid_teleop.app.session import PushDirection, SimulationSession
from humanoid_teleop.common.config import AppConfig, ControlMode
from humanoid_teleop.control.balance import BalanceStatus

GRAVITY = 9.81


def _session(config: AppConfig, mode: ControlMode) -> SimulationSession:
    control = dataclasses.replace(config.control, mode=mode)
    return SimulationSession(dataclasses.replace(config, control=control))


def _run(session: SimulationSession, seconds: float) -> None:
    session.advance(round(seconds / session.simulation.timestep))


def _push_and_watch(
    session: SimulationSession, direction: PushDirection, force: float, seconds: float = 4.0
) -> bool:
    """Settle 1 s, push, watch; True if the robot is still up."""
    _run(session, 1.0)
    session.push(direction, force)
    for _ in range(round(seconds / 0.05)):
        _run(session, 0.05)
        if session.status().fallen:
            return False
    return True


def test_stand_test_balance_controller_holds_still(config: AppConfig) -> None:
    session = _session(config, "balance")
    _run(session, 0.5)
    settled_height = session.status().base_height
    _run(session, 7.5)
    status = session.status()
    assert not status.fallen
    assert status.balance_status is BalanceStatus.STABLE
    assert status.balance is not None
    assert np.linalg.norm(status.balance.com_error) < 0.02
    assert status.base_height == pytest.approx(settled_height, abs=0.005)
    assert status.torque_usage < 0.5
    left, right = status.state.feet
    assert left.in_contact and right.in_contact
    assert left.normal_force + right.normal_force == pytest.approx(
        session.simulation.robot.total_mass * GRAVITY, rel=0.02
    )


def test_posture_controller_stands_without_com_feedback(config: AppConfig) -> None:
    session = _session(config, "posture")
    _run(session, 5.0)
    status = session.status()
    assert not status.fallen
    assert status.cop is None


def test_passive_robot_falls(config: AppConfig) -> None:
    session = _session(config, "passive")
    _run(session, 3.0)
    assert session.status().fallen
    assert session.status().balance_status is BalanceStatus.FALLEN


@pytest.mark.parametrize("direction", list(PushDirection))
def test_small_push_is_recovered(config: AppConfig, direction: PushDirection) -> None:
    session = _session(config, "balance")
    assert _push_and_watch(session, direction, config.disturbance.small_force)
    status = session.status()
    assert status.balance_status is BalanceStatus.STABLE
    assert status.last_recovery_time is not None
    assert status.last_recovery_time < 3.0


def test_large_push_is_detected_as_falling_before_the_fall(config: AppConfig) -> None:
    session = _session(config, "balance")
    _run(session, 1.0)
    session.push(PushDirection.FORWARD, config.disturbance.large_force)
    falling_at = fallen_at = None
    for _ in range(200):
        _run(session, 0.01)
        status = session.status()
        if falling_at is None and status.balance_status is BalanceStatus.FALLING:
            falling_at = status.sim_time
        if status.fallen:
            fallen_at = status.sim_time
            break
    assert falling_at is not None and fallen_at is not None
    # The capture point leaves the support polygon well before the body hits the
    # fall thresholds: that lead time is what a stepping controller would use.
    assert fallen_at - falling_at > 0.2


@pytest.mark.parametrize(
    ("direction", "force"), [(PushDirection.FORWARD, 75.0), (PushDirection.BACKWARD, 55.0)]
)
def test_balance_controller_survives_pushes_that_topple_posture_control(
    config: AppConfig, direction: PushDirection, force: float
) -> None:
    assert not _push_and_watch(_session(config, "posture"), direction, force)
    assert _push_and_watch(_session(config, "balance"), direction, force)


def test_controlled_simulation_is_deterministic(config: AppConfig) -> None:
    def run() -> np.ndarray:
        session = _session(config, "balance")
        _push_and_watch(session, PushDirection.LEFT, 40.0, seconds=1.0)
        data = session.simulation.data
        return np.concatenate([data.qpos, data.qvel])

    np.testing.assert_array_equal(run(), run())


def test_reset_places_the_standing_posture_on_the_floor(config: AppConfig) -> None:
    session = _session(config, "balance")
    _run(session, 1.0)
    session.reset()
    state = session.status().state
    lowest = min(float(foot.contact_points[:, 2].min()) for foot in state.feet)
    assert lowest == pytest.approx(0.0, abs=1e-9)
    knee = session.simulation.robot.joint_index("left_knee_joint")
    assert state.joint_positions[knee] == pytest.approx(0.4)
    assert state.time == 0.0


def test_mode_can_change_while_running(config: AppConfig) -> None:
    session = _session(config, "posture")
    _run(session, 0.5)
    session.mode = "balance"
    _run(session, 2.0)
    assert session.status().cop is not None
    assert not session.status().fallen
