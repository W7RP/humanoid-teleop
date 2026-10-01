from __future__ import annotations

import logging

import pytest

from humanoid_teleop.app.session import SimulationSession
from humanoid_teleop.common.config import AppConfig


@pytest.fixture
def session(config: AppConfig) -> SimulationSession:
    return SimulationSession(config)


def test_paused_session_does_not_advance(session: SimulationSession) -> None:
    session.tick(0.5)
    assert session.status().sim_time == 0.0
    assert not session.status().running


def test_running_session_advances_with_wall_time(session: SimulationSession) -> None:
    session.start()
    for _ in range(30):
        session.tick(1 / 60)
    assert session.status().sim_time == pytest.approx(0.5, abs=0.002)
    assert session.status().real_time_factor > 0.5


def test_speed_scales_simulated_time(session: SimulationSession) -> None:
    session.speed = 0.25
    session.start()
    for _ in range(60):
        session.tick(1 / 60)
    assert session.status().sim_time == pytest.approx(0.25, abs=0.002)


def test_fall_is_reported_once_and_reset_recovers(
    session: SimulationSession, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING):
        session.advance(1500)
        session.advance(500)
    assert session.status().fallen
    assert [r.getMessage() for r in caplog.records].count("robot fell") == 1

    session.reset()
    status = session.status()
    assert status.sim_time == 0.0
    assert not status.fallen
    assert status.base_tilt_deg == pytest.approx(0.0, abs=1.0)


def test_session_without_renderer_returns_no_frame(session: SimulationSession) -> None:
    assert session.render_third_person() is None
