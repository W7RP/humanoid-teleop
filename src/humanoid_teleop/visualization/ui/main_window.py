"""Main window: robot views, operator video, run and disturbance controls, status.

The window owns no robotics logic. Each timer tick it tells the session how
much wall time passed, then displays the rendered frame and status; buttons
forward to session methods.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import QEvent, Qt, QTimer
from PySide6.QtGui import QCloseEvent, QKeyEvent, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QSizePolicy,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from humanoid_teleop.app.replay_session import Replay
from humanoid_teleop.app.session import PushDirection, SessionStatus, SimulationSession
from humanoid_teleop.common.config import CONTROL_MODES, DisturbanceConfig, ViewMode
from humanoid_teleop.common.math import yaw_angle
from humanoid_teleop.recording.recorder import SessionRecorder
from humanoid_teleop.visualization.cameras import RgbImage
from humanoid_teleop.visualization.pose_overlay import blank_canvas, draw_pose
from humanoid_teleop.visualization.ui.balance_view import BalanceView
from humanoid_teleop.visualization.ui.drive_keys import DRIVE_HELP, DRIVE_KEYS, drive_command
from humanoid_teleop.visualization.ui.forms import RowForm
from humanoid_teleop.visualization.ui.intent_format import intent_rows
from humanoid_teleop.visualization.ui.qt_images import to_qimage
from humanoid_teleop.visualization.ui.status_format import (
    STATE_SOURCE_LABELS,
    Row,
    estimation_rows,
    status_rows,
)
from humanoid_teleop.visualization.ui.views import VIEW_LABELS, layout_for, next_view

SPEED_CHOICES = (0.1, 0.25, 0.5, 1.0, 2.0)
NOISE_CHOICES = (0.0, 1.0, 3.0, 10.0)
_SIDE_PANEL_WIDTH = 300
_INTENT_PANEL_WIDTH = 360


class MainWindow(QMainWindow):
    def __init__(
        self,
        session: SimulationSession,
        frame_rate: float,
        disturbance: DisturbanceConfig,
        pose_threshold: float = 0.5,
        *,
        view: ViewMode = "split",
        pov_frame_rate: float = 30.0,
        new_recording: Callable[[], Path] | None = None,
        replay: Replay | None = None,
    ) -> None:
        """``new_recording`` names the directory for the next saved recording
        (no Record button without it); ``replay`` puts the window in playback mode."""
        super().__init__()
        self._session = session
        self._disturbance = disturbance
        self._pose_threshold = pose_threshold
        self._view: ViewMode = view
        self._new_recording = new_recording
        self._replay = replay
        self._pov_period = 1.0 / pov_frame_rate
        self._last_pov = -math.inf
        self._has_operator = session.status().teleop is not None
        self.setWindowTitle("Humanoid Teleop")

        self._held_keys: frozenset[str] = frozenset()
        root = QVBoxLayout()
        root.addLayout(self._build_run_controls())
        root.addLayout(self._build_disturbance_controls())
        body = QHBoxLayout()
        body.addLayout(self._build_views(), 1)
        body.addWidget(self._build_side_panel())
        root.addLayout(body, 1)
        container = QWidget()
        container.setLayout(root)
        self.setCentralWidget(container)
        self.resize(1320, 820)
        self._apply_view()
        if self._replay is not None:
            self._lock_for_replay()
        self._viewport.setFocus()

        self._last_tick = time.perf_counter()
        self._timer = QTimer(self)
        self._timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._timer.timeout.connect(self._on_tick)
        self._timer.start(round(1000.0 / frame_rate))
        self._refresh()

    def _build_views(self) -> QVBoxLayout:
        self._viewport = _image_label("viewport", "rendering unavailable", 640, 360)
        # Drive keys reach the window from the viewport; a focused combo box
        # would eat letters for its own search.
        self._viewport.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        # Below the main view, as the operator would arrange it: themselves on
        # the left, what the robot sees on the right.
        self._operator = _image_label("operatorView", "operator video", 320, 200)
        self._pov = _image_label("povView", "robot camera unavailable", 320, 200)
        self._operator_pane = _captioned("Operator", self._operator)
        self._pov_pane = _captioned("Robot POV (head camera)", self._pov)
        self._intent = RowForm("Operator intent", "intent")
        self._intent.setFixedWidth(_INTENT_PANEL_WIDTH)
        lower = QHBoxLayout()
        lower.addWidget(self._operator_pane, 1)
        lower.addWidget(self._pov_pane, 1)
        lower.addWidget(self._intent)
        self._lower_row = QWidget()
        self._lower_row.setLayout(lower)
        views = QVBoxLayout()
        views.addWidget(self._viewport, 3)
        views.addWidget(self._lower_row, 2)
        return views

    def _build_side_panel(self) -> QWidget:
        self._status_form = QFormLayout()
        self._status_labels: dict[str, QLabel] = {}
        status_box = QWidget()
        status_box.setLayout(self._status_form)
        self._estimation = RowForm("Estimate vs ground truth", "estimation")
        tabs = QTabWidget()
        tabs.setObjectName("sideTabs")
        tabs.addTab(status_box, "Robot")
        tabs.addTab(self._estimation, "Estimation")

        self._balance_view = BalanceView()
        balance_layout = QVBoxLayout()
        balance_layout.addWidget(self._balance_view)
        balance_box = QGroupBox("Support polygon (top view, forward up)")
        balance_box.setLayout(balance_layout)

        side = QVBoxLayout()
        side.addWidget(tabs)
        side.addWidget(balance_box, 1)
        panel = QWidget()
        panel.setLayout(side)
        panel.setFixedWidth(_SIDE_PANEL_WIDTH)
        return panel

    def _build_run_controls(self) -> QHBoxLayout:
        self._run_button = QPushButton("Start")
        self._run_button.setObjectName("runButton")
        self._run_button.clicked.connect(self._toggle_running)
        reset_button = QPushButton("Reset")
        reset_button.setObjectName("resetButton")
        reset_button.clicked.connect(self._reset)
        self._speed = QComboBox()
        for speed in SPEED_CHOICES:
            self._speed.addItem(f"{speed:g}x", speed)
        self._speed.setCurrentIndex(SPEED_CHOICES.index(1.0))
        self._speed.currentIndexChanged.connect(self._speed_changed)
        self._mode = QComboBox()
        self._mode.setObjectName("modeCombo")
        self._mode.addItems(list(CONTROL_MODES))
        self._mode.setCurrentText(self._session.mode)
        self._mode.currentTextChanged.connect(self._mode_changed)
        self._markers = QCheckBox("Balance markers")
        self._markers.setChecked(True)
        self._teleop = QCheckBox("Teleop")
        self._teleop.setObjectName("teleopToggle")
        self._teleop.setChecked(self._session.teleop_enabled)
        self._teleop.setEnabled(self._session.status().teleop is not None)
        self._teleop.toggled.connect(self._teleop_toggled)
        self._view_combo = QComboBox()
        self._view_combo.setObjectName("viewCombo")
        for mode, label in VIEW_LABELS.items():
            self._view_combo.addItem(label, mode)
        self._view_combo.setCurrentIndex(self._view_combo.findData(self._view))
        self._view_combo.currentIndexChanged.connect(self._view_changed)

        controls = QHBoxLayout()
        controls.addWidget(self._run_button)
        controls.addWidget(reset_button)
        controls.addWidget(self._build_record_button())
        controls.addWidget(QLabel("Speed"))
        controls.addWidget(self._speed)
        controls.addSpacing(16)
        controls.addWidget(QLabel("Controller"))
        controls.addWidget(self._mode)
        controls.addSpacing(16)
        controls.addWidget(self._markers)
        controls.addWidget(self._teleop)
        controls.addSpacing(16)
        controls.addWidget(QLabel("View (V)"))
        controls.addWidget(self._view_combo)
        controls.addSpacing(16)
        controls.addWidget(self._recording_label)
        controls.addStretch(1)
        drive_help = QLabel(DRIVE_HELP)
        drive_help.setStyleSheet("color: #888;")
        controls.addWidget(drive_help)
        return controls

    def _build_disturbance_controls(self) -> QHBoxLayout:
        disturbance = self._disturbance
        self._direction = QComboBox()
        self._direction.setObjectName("pushDirection")
        for direction in PushDirection:
            self._direction.addItem(direction.value, direction)
        small = QPushButton(f"Push {disturbance.small_force:g} N")
        small.setObjectName("pushSmall")
        small.clicked.connect(lambda: self._push(disturbance.small_force))
        large = QPushButton(f"Push {disturbance.large_force:g} N")
        large.setObjectName("pushLarge")
        large.clicked.connect(lambda: self._push(disturbance.large_force))

        controls = QHBoxLayout()
        controls.addWidget(
            QLabel(f"Push {disturbance.body} for {1000 * disturbance.duration:g} ms:")
        )
        controls.addWidget(self._direction)
        controls.addWidget(small)
        controls.addWidget(large)
        controls.addSpacing(24)
        self._source = QComboBox()
        self._source.setObjectName("stateSource")
        for source, label in STATE_SOURCE_LABELS.items():
            self._source.addItem(label, source)
        self._source.setCurrentIndex(self._source.findData(self._session.state_source))
        self._source.currentIndexChanged.connect(self._source_changed)
        self._noise = QComboBox()
        self._noise.setObjectName("noiseScale")
        for scale in NOISE_CHOICES:
            self._noise.addItem(f"{scale:g}x", scale)
        current = self._noise.findData(self._session.sensor_noise_scale)
        if current < 0:
            self._noise.addItem(
                f"{self._session.sensor_noise_scale:g}x", self._session.sensor_noise_scale
            )
            current = self._noise.count() - 1
        self._noise.setCurrentIndex(current)
        self._noise.currentIndexChanged.connect(self._noise_changed)
        controls.addWidget(QLabel("Controllers see"))
        controls.addWidget(self._source)
        controls.addWidget(QLabel("Sensor noise"))
        controls.addWidget(self._noise)
        controls.addStretch(1)
        return controls

    def _source_changed(self) -> None:
        self._session.state_source = self._source.currentData()

    def _noise_changed(self) -> None:
        self._session.sensor_noise_scale = float(self._noise.currentData())

    def _toggle_running(self) -> None:
        if self._session.running:
            self._session.pause()
        else:
            self._session.start()
            self._last_tick = time.perf_counter()
        self._run_button.setText("Pause" if self._session.running else "Start")
        self._refresh()

    def _reset(self) -> None:
        self._release_drive()
        self._session.reset()
        self._refresh()

    def _speed_changed(self) -> None:
        self._session.speed = float(self._speed.currentData())

    def _mode_changed(self, mode: str) -> None:
        self._session.mode = mode
        self._refresh()

    def _teleop_toggled(self, enabled: bool) -> None:
        self._session.teleop_enabled = enabled

    def _push(self, force: float) -> None:
        self._session.push(PushDirection(self._direction.currentData()), force)

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802 (Qt override)
        if not self._drive_key(event, pressed=True):
            super().keyPressEvent(event)

    def keyReleaseEvent(self, event: QKeyEvent) -> None:  # noqa: N802 (Qt override)
        if not self._drive_key(event, pressed=False):
            super().keyReleaseEvent(event)

    def _drive_key(self, event: QKeyEvent, pressed: bool) -> bool:
        key = event.text().upper()
        if self._replay is not None and key in DRIVE_KEYS:
            return True  # a replay drives itself
        if key == "V":
            if pressed and not event.isAutoRepeat():
                self.set_view(next_view(self._view))
            return True
        if key not in DRIVE_KEYS:
            return False
        if not event.isAutoRepeat():
            self._held_keys = self._held_keys | {key} if pressed else self._held_keys - {key}
            self._session.drive(drive_command(self._held_keys, self._session.drive_envelope))
        return True

    def changeEvent(self, event: QEvent) -> None:  # noqa: N802 (Qt override)
        # Key releases are not delivered to an inactive window: stop on switching away.
        if event.type() == QEvent.Type.ActivationChange and not self.isActiveWindow():
            self._release_drive()
        super().changeEvent(event)

    def _release_drive(self) -> None:
        if self._held_keys:
            self._held_keys = frozenset()
            self._session.drive(None)

    def _on_tick(self) -> None:
        self._show_replay_progress()
        now = time.perf_counter()
        self._session.tick(now - self._last_tick)
        self._last_tick = now
        self._refresh()

    @property
    def view(self) -> ViewMode:
        return self._view

    def set_view(self, mode: ViewMode) -> None:
        self._view = mode
        self._last_pov = -math.inf  # draw a newly shown POV at once
        self._view_combo.setCurrentIndex(self._view_combo.findData(mode))
        self._apply_view()
        self._refresh()

    def _view_changed(self) -> None:
        mode = self._view_combo.currentData()
        if mode != self._view:
            self.set_view(mode)

    def _apply_view(self) -> None:
        layout = layout_for(self._view)
        self._operator_pane.setVisible(self._has_operator)
        self._intent.setVisible(self._has_operator)
        self._pov_pane.setVisible(layout.pov_panel)
        self._lower_row.setVisible(self._has_operator or layout.pov_panel)

    def _refresh(self) -> None:
        # Only the views on screen are rendered: each costs a full scene draw.
        layout = layout_for(self._view)
        if layout.main_first_person:
            _show_image(self._viewport, self._session.render_first_person(full_size=True))
        else:
            show_balance = self._markers.isChecked()
            _show_image(self._viewport, self._session.render_third_person(show_balance))
        now = time.perf_counter()
        if layout.pov_panel and now - self._last_pov >= self._pov_period:
            self._last_pov = now
            _show_image(self._pov, self._session.render_first_person())
        status = self._session.status()
        for row in status_rows(status):
            self._show_row(row)
        self._estimation.show_rows(estimation_rows(status))
        heading = yaw_angle(status.state.base_orientation)
        self._balance_view.show_balance(status.balance, status.cop, heading)
        self._show_operator(status)

    def _show_operator(self, status: SessionStatus) -> None:
        teleop = status.teleop
        if teleop is not None:
            self._intent.show_rows(intent_rows(teleop.intent, teleop.locomotion_available))
        perception = teleop.perception if teleop is not None else None
        if perception is None:
            return
        frame = perception.sample.frame
        image = frame.image if frame is not None else blank_canvas(*perception.raw.image_size)
        _show_image(self._operator, draw_pose(image, perception.filtered, self._pose_threshold))

    def _show_row(self, row: Row) -> None:
        label = self._status_labels.get(row.key)
        if label is None:
            label = QLabel()
            label.setObjectName(f"status_{row.key}")
            label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            self._status_labels[row.key] = label
            self._status_form.addRow(row.title, label)
        label.setText(row.text)
        label.setStyleSheet(f"color: {row.color};" if row.color else "")

    def _build_record_button(self) -> QPushButton:
        self._record_button = QPushButton("Record")
        self._record_button.setObjectName("recordButton")
        self._record_button.setCheckable(True)
        self._record_button.setChecked(self._session.recording)
        self._record_button.setVisible(self._new_recording is not None)
        self._record_button.toggled.connect(self._record_toggled)
        self._recording_label = QLabel(self._recording_text())
        self._recording_label.setObjectName("recordingLabel")
        return self._record_button

    def _record_toggled(self, recording: bool) -> None:
        if recording and not self._session.recording:
            self._session.start_recording(SessionRecorder())  # resets the robot
            self._recording_label.setText(self._recording_text())
        elif not recording and self._session.recording:
            self._save_recording()

    def _save_recording(self) -> None:
        assert self._new_recording is not None
        path = self._session.stop_recording(self._new_recording())
        self._recording_label.setText(f"saved {path.name}")
        self._recording_label.setToolTip(str(path))

    def _recording_text(self) -> str:
        if self._replay is not None:
            r = self._replay
            return f"replay {r.recording.directory.name}: {self._session.step}/{r.recording.steps}"
        return "recording" if self._session.recording else ""

    def _lock_for_replay(self) -> None:
        """Nothing may change a replay but its recording."""
        for widget in (
            self._mode,
            self._teleop,
            self._direction,
            self._source,
            self._noise,
            self._record_button,
            *self.findChildren(QPushButton, "resetButton"),
            *self.findChildren(QPushButton, "pushSmall"),
            *self.findChildren(QPushButton, "pushLarge"),
        ):
            widget.setEnabled(False)

    def _show_replay_progress(self) -> None:
        if self._replay is None:
            return
        text = self._recording_text()
        if self._replay.finished:
            match = self._replay.comparison()
            text += (
                " (identical)"
                if match.exact
                else f" (differs from step {match.first_divergence_step})"
            )
            self._run_button.setText("Start")
        self._recording_label.setText(text)

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802 (Qt override)
        self._timer.stop()
        if self._session.recording and self._new_recording is not None:
            self._save_recording()
        self._session.close()
        super().closeEvent(event)


def _image_label(name: str, placeholder: str, width: int, height: int) -> QLabel:
    label = QLabel(placeholder)
    label.setObjectName(name)
    label.setAlignment(Qt.AlignmentFlag.AlignCenter)
    label.setMinimumSize(width, height)
    label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
    label.setStyleSheet("background-color: #111; color: #888;")
    return label


def _captioned(caption: str, content: QWidget) -> QWidget:
    title = QLabel(caption)
    title.setStyleSheet("color: #666;")
    column = QVBoxLayout()
    column.setContentsMargins(0, 0, 0, 0)
    column.addWidget(title)
    column.addWidget(content, 1)
    pane = QWidget()
    pane.setLayout(column)
    return pane


def _show_image(label: QLabel, image: RgbImage | None) -> None:
    """Fit an image into a label, keeping its aspect ratio; None leaves it as is."""
    if image is None:
        return
    pixmap = QPixmap.fromImage(to_qimage(image))
    label.setPixmap(
        pixmap.scaled(
            label.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
    )
