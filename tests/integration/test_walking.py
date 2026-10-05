"""Walking end to end: manual commands through the session, on the physics."""

from __future__ import annotations

import math
from collections.abc import Iterator

import numpy as np
import pytest

from humanoid_teleop.app.perception_pipeline import PerceptionPipeline, open_pose_source
from humanoid_teleop.app.session import SimulationSession
from humanoid_teleop.app.teleop_input import SimClockTeleopInput
from humanoid_teleop.common.config import AppConfig
from humanoid_teleop.common.math import yaw_angle
from humanoid_teleop.common.types import GaitMode, LocomotionCommand
from humanoid_teleop.control.balance import BalanceStatus
from humanoid_teleop.locomotion.gait_controller import WalkingPhase


def _walk(vx: float, vy: float = 0.0, wz: float = 0.0) -> LocomotionCommand:
    return LocomotionCommand(vx, vy, wz, GaitMode.WALK)


@pytest.fixture
def session(config: AppConfig) -> Iterator[SimulationSession]:
    session = SimulationSession(config)
    yield session
    session.close()


def _run(session: SimulationSession, seconds: float) -> None:
    """Advance, checking for a fall every 0.1 s."""
    for _ in range(round(seconds / 0.1)):
        session.advance(round(0.1 / session.simulation.timestep))
        assert not session.status().fallen, f"fell at {session.simulation.time:.1f} s"


def test_walks_forward_then_stops_and_stands_again(session: SimulationSession) -> None:
    standing_height = session.status().base_height
    session.drive(_walk(0.15))
    _run(session, 10.0)
    status = session.status()
    assert status.walking is not None and status.walking.phase is WalkingPhase.STEPPING
    assert status.balance_status is BalanceStatus.WALKING
    assert status.drive_source == "manual"
    # Lowering 1 s, a ramp of two steps, then 0.15 m/s.
    assert status.state.base_position[0] == pytest.approx(1.2, abs=0.25)
    assert abs(status.state.base_position[1]) < 0.15

    session.drive(None)
    _run(session, 5.0)
    status = session.status()
    assert status.walking is None and status.drive_source == "none"
    assert status.balance_status is BalanceStatus.STABLE
    assert status.base_height == pytest.approx(standing_height, abs=0.01)


def test_turns_in_place(session: SimulationSession) -> None:
    session.drive(_walk(0.0, 0.0, 0.3))
    _run(session, 12.0)
    state = session.status().state
    # Stepping starts after the 1 s lowering; the turn rate ramps over two steps.
    expected = 0.3 * 10.4
    error = math.remainder(yaw_angle(state.base_orientation) - expected, math.tau)
    assert abs(math.degrees(error)) < 25
    assert np.linalg.norm(state.base_position[:2]) < 0.3


def test_steps_sideways_and_backward(session: SimulationSession) -> None:
    session.drive(_walk(0.0, 0.1))
    _run(session, 8.0)
    position = session.status().state.base_position.copy()
    assert position[1] > 0.5 and abs(position[0]) < 0.3
    session.drive(_walk(-0.15))
    _run(session, 8.0)
    moved = session.status().state.base_position - position
    assert moved[0] < -0.7 and abs(moved[1]) < 0.3


def test_commands_outside_the_envelope_are_clamped(session: SimulationSession) -> None:
    session.drive(_walk(0.5, 0.3, 1.0))
    _run(session, 4.0)
    walking = session.status().walking
    assert walking is not None and walking.clamped
    command = walking.command
    assert (command.forward_velocity, command.lateral_velocity, command.yaw_rate) == (0.1, 0, 0.3)


def test_posture_mode_cannot_walk(session: SimulationSession) -> None:
    session.mode = "posture"
    session.drive(_walk(0.15))
    assert not session.locomotion_available
    _run(session, 2.0)
    status = session.status()
    assert status.walking is None
    assert np.linalg.norm(status.state.base_position[:2]) < 0.05


def test_manual_drive_overrides_the_operator(config: AppConfig) -> None:
    session = SimulationSession(config)
    pipeline = PerceptionPipeline(open_pose_source("synthetic:walk", config), config, "none")
    session.attach_teleop(SimClockTeleopInput(pipeline))
    try:
        _run(session, 4.0)
        status = session.status()
        assert status.drive_source == "operator" and status.walking is not None
        assert status.walking.command.forward_velocity > 0.05
        session.drive(_walk(0.0, 0.0, 0.2))
        _run(session, 1.0)
        status = session.status()
        assert status.drive_source == "manual"
        assert status.walking is not None and status.walking.command.yaw_rate == 0.2
        session.drive(None)
        _run(session, 0.5)
        assert session.status().drive_source == "operator"
    finally:
        session.close()
