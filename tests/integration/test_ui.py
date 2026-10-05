"""Smoke test of the Qt front end on the offscreen platform (no display needed)."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QComboBox, QLabel, QPushButton, QWidget

from humanoid_teleop.app.replay_session import open_replay
from humanoid_teleop.app.session import SimulationSession
from humanoid_teleop.common.config import AppConfig
from humanoid_teleop.recording.recorder import SessionRecorder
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


def _label(window: QWidget, name: str) -> QLabel:
    label = window.findChild(QLabel, name)
    assert label is not None, name
    return label


def _button(window: QWidget, name: str) -> QPushButton:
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


def test_pose_window_shows_synthetic_angles_and_switches_filter(
    qt_app: QApplication, config: AppConfig
) -> None:
    from humanoid_teleop.app.perception_pipeline import PerceptionPipeline, open_pose_source
    from humanoid_teleop.app.perception_runner import PerceptionRunner
    from humanoid_teleop.visualization.ui.pose_window import PoseWindow

    pipeline = PerceptionPipeline(open_pose_source("synthetic:wave", config), config, "none")
    runner = PerceptionRunner(pipeline)
    runner.start()
    window = PoseWindow(
        runner,
        description="synthetic: wave",
        filter_kind="none",
        canvas_size=(640, 480),
        confidence_threshold=0.5,
        frame_rate=30.0,
    )
    try:
        QTest.qWait(400)
        elevation = _label(window, "angle_R arm raised")
        assert elevation.text().strip() == "150.0°"
        assert _label(window, "angle_L knee").text().strip() == "0.0°"
        combo = window.findChild(QComboBox, "filterCombo")
        assert combo is not None
        combo.setCurrentText("one_euro")
        QTest.qWait(200)
        assert pipeline.filter_kind == "one_euro"
        assert _label(window, "stat_Filter").text() == "one_euro"
    finally:
        window.close()


def test_main_window_shows_teleop_and_toggles_it(qt_app: QApplication, config: AppConfig) -> None:
    from PySide6.QtWidgets import QCheckBox

    from humanoid_teleop.app.perception_pipeline import PerceptionPipeline, open_pose_source
    from humanoid_teleop.app.teleop_input import SimClockTeleopInput

    session = SimulationSession(config)
    pipeline = PerceptionPipeline(open_pose_source("synthetic:arms", config), config, "none")
    session.attach_teleop(SimClockTeleopInput(pipeline))
    window = MainWindow(session, config.viewer.frame_rate, config.disturbance)
    try:
        session.advance(500)
        QTest.qWait(100)
        assert _label(window, "status_teleop").text() == "DRIVING"
        operator_view = window.findChild(QLabel, "operatorView")
        assert operator_view is not None and not operator_view.isHidden()
        toggle = window.findChild(QCheckBox, "teleopToggle")
        assert toggle is not None and toggle.isEnabled()
        toggle.setChecked(False)
        assert not session.teleop_enabled
        QTest.qWait(100)
        assert _label(window, "status_teleop").text() == "OFF"
    finally:
        window.close()  # closes the session and its pose source


def test_intent_panel_shows_the_operator_intent(qt_app: QApplication, config: AppConfig) -> None:
    from humanoid_teleop.app.perception_pipeline import PerceptionPipeline, open_pose_source
    from humanoid_teleop.app.teleop_input import SimClockTeleopInput

    session = SimulationSession(config)
    pipeline = PerceptionPipeline(open_pose_source("synthetic:walk", config), config, "none")
    session.attach_teleop(SimClockTeleopInput(pipeline))
    window = MainWindow(session, config.viewer.frame_rate, config.disturbance)
    try:
        session.advance(1500)  # 3 s of walking in place
        QTest.qWait(100)
        assert _label(window, "intent_Intent").text() == "WALK"
        assert _label(window, "intent_Locomotion").text() == "executing"
        assert _label(window, "status_walk_phase").text() == "STEPPING (operator)"
    finally:
        window.close()


def test_drive_keys_walk_the_robot(window: MainWindow, session: SimulationSession) -> None:
    QTest.keyPress(window, Qt.Key.Key_W)
    assert session.status().drive_source == "manual"
    session.advance(2000)  # 4 s
    QTest.qWait(100)
    assert _label(window, "status_walk_phase").text() == "STEPPING (manual)"
    assert _label(window, "status_walk_cmd").text() == "+0.25 +0.00 +0.00"
    QTest.keyRelease(window, Qt.Key.Key_W)
    assert session.status().drive_source == "none"


def _visible(window: MainWindow, name: str) -> bool:
    widget = window.findChild(QLabel, name)
    assert widget is not None
    return widget.isVisibleTo(window)


def test_view_modes_show_the_robot_pov_where_chosen(window: MainWindow) -> None:
    combo = window.findChild(QComboBox, "viewCombo")
    assert combo is not None
    window.show()
    window.set_view("third")
    assert not _visible(window, "povView")
    combo.setCurrentIndex(combo.findData("split"))
    assert window.view == "split" and _visible(window, "povView")
    assert not _visible(window, "operatorView")  # no operator attached
    window.set_view("first")
    assert not _visible(window, "povView")  # the head camera is the main view


def test_v_key_cycles_the_view(window: MainWindow) -> None:
    window.set_view("third")
    seen = []
    for _ in range(3):
        QTest.keyClick(window, Qt.Key.Key_V)
        seen.append(window.view)
    assert seen == ["first", "split", "third"]


def test_estimation_tab_and_state_source_selector(
    window: MainWindow, session: SimulationSession
) -> None:
    session.advance(100)
    QTest.qWait(100)
    assert _label(window, "estimation_Controllers see").text() == "Estimate (EKF)"
    source = window.findChild(QComboBox, "stateSource")
    noise = window.findChild(QComboBox, "noiseScale")
    assert source is not None and noise is not None
    source.setCurrentIndex(source.findData("ground_truth"))
    noise.setCurrentIndex(noise.findData(0.0))
    assert session.state_source == "ground_truth" and session.sensor_noise_scale == 0.0


def test_record_button_records_and_saves(
    qt_app: QApplication, config: AppConfig, tmp_path: Path
) -> None:
    session = SimulationSession(config)
    window = MainWindow(
        session, config.viewer.frame_rate, config.disturbance, new_recording=lambda: tmp_path / "r1"
    )
    try:
        button = window.findChild(QPushButton, "recordButton")
        assert button is not None and button.isVisibleTo(window)
        button.setChecked(True)
        assert session.recording
        session.advance(200)
        button.setChecked(False)
        assert not session.recording
        assert (tmp_path / "r1" / "meta.json").is_file()
        assert _label(window, "recordingLabel").text() == "saved r1"
    finally:
        window.close()


def test_replay_window_locks_the_controls(
    qt_app: QApplication, config: AppConfig, tmp_path: Path
) -> None:
    session = SimulationSession(config)
    session.start_recording(SessionRecorder())
    session.advance(100)
    path = session.stop_recording(tmp_path / "short")
    session.close()
    replay = open_replay(path)
    window = MainWindow(replay.session, config.viewer.frame_rate, config.disturbance, replay=replay)
    try:
        for name in ("pushSmall", "resetButton"):
            button = window.findChild(QPushButton, name)
            assert button is not None and not button.isEnabled()
        mode = window.findChild(QComboBox, "modeCombo")
        assert mode is not None and not mode.isEnabled()
        QTest.keyPress(window, Qt.Key.Key_W)
        assert replay.session.status().drive_source == "none"  # drive keys do nothing
        replay.run_to_end()
        QTest.qWait(100)
        assert _label(window, "recordingLabel").text().endswith("100/100 (identical)")
    finally:
        window.close()
