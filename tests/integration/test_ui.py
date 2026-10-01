"""Smoke test of the Qt front end on the offscreen platform (no display needed)."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QComboBox, QLabel, QPushButton

from humanoid_teleop.app.session import SimulationSession
from humanoid_teleop.common.config import AppConfig
from humanoid_teleop.visualization.ui.main_window import MainWindow

pytestmark = pytest.mark.ui


@pytest.fixture(scope="module")
def qt_app() -> QApplication:
    existing = QApplication.instance()
    return existing if isinstance(existing, QApplication) else QApplication([])


@pytest.fixture
def session(config: AppConfig) -> SimulationSession:
    return SimulationSession(config)


@pytest.fixture
def window(
    qt_app: QApplication, session: SimulationSession, config: AppConfig
) -> Iterator[MainWindow]:
    win = MainWindow(session, config.viewer.frame_rate, config.disturbance)
    yield win
    win.close()


def _label(window: MainWindow, name: str) -> QLabel:
    label = window.findChild(QLabel, name)
    assert label is not None, name
    return label


def _button(window: MainWindow, name: str) -> QPushButton:
    button = window.findChild(QPushButton, name)
    assert button is not None, name
    return button


def test_start_pause_and_reset_drive_the_session(
    window: MainWindow, session: SimulationSession
) -> None:
    run = _button(window, "runButton")
    state = _label(window, "status_state")
    assert state.text() == "PAUSED"

    run.click()
    assert session.running
    assert run.text() == "Pause"
    assert state.text() == "RUNNING"
    run.click()
    assert not session.running
    assert state.text() == "PAUSED"


def test_status_panel_reports_a_fall_and_reset_clears_it(
    window: MainWindow, session: SimulationSession
) -> None:
    mode = window.findChild(QComboBox, "modeCombo")
    assert mode is not None
    mode.setCurrentText("passive")
    assert session.mode == "passive"
    posture = _label(window, "status_posture")
    session.advance(2000)  # 4 s of passive physics: the robot collapses
    QTest.qWait(100)  # let the window's refresh timer fire
    assert posture.text() == "FALLEN"
    assert _label(window, "status_balance").text() == "FALLEN"

    _button(window, "resetButton").click()
    assert posture.text() == "UPRIGHT"
    assert session.status().sim_time == 0.0


def test_large_push_button_knocks_the_robot_over(
    window: MainWindow, session: SimulationSession
) -> None:
    assert session.mode == "balance"
    session.advance(500)
    _button(window, "pushLarge").click()
    session.advance(1500)
    assert session.status().fallen
