"""Main window: third-person viewport, run and disturbance controls, status.

The window owns no robotics logic. Each timer tick it tells the session how
much wall time passed, then displays the rendered frame and status; buttons
forward to session methods.
"""

from __future__ import annotations

import time

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QCloseEvent, QPixmap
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
    QVBoxLayout,
    QWidget,
)

from humanoid_teleop.app.session import PushDirection, SessionStatus, SimulationSession
from humanoid_teleop.common.config import CONTROL_MODES, DisturbanceConfig
from humanoid_teleop.common.math import yaw_angle
from humanoid_teleop.visualization.pose_overlay import blank_canvas, draw_pose
from humanoid_teleop.visualization.ui.balance_view import BalanceView
from humanoid_teleop.visualization.ui.forms import RowForm
from humanoid_teleop.visualization.ui.intent_format import intent_rows
from humanoid_teleop.visualization.ui.qt_images import to_qimage
from humanoid_teleop.visualization.ui.status_format import Row, status_rows

SPEED_CHOICES = (0.1, 0.25, 0.5, 1.0, 2.0)
_SIDE_PANEL_WIDTH = 280
_INTENT_PANEL_WIDTH = 360


class MainWindow(QMainWindow):
    def __init__(
        self,
        session: SimulationSession,
        frame_rate: float,
        disturbance: DisturbanceConfig,
        pose_threshold: float = 0.5,
    ) -> None:
        super().__init__()
        self._session = session
        self._disturbance = disturbance
        self._pose_threshold = pose_threshold
        self.setWindowTitle("Humanoid Teleop")

        self._viewport = QLabel("rendering unavailable")
        self._viewport.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._viewport.setMinimumSize(640, 360)
        self._viewport.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self._viewport.setStyleSheet("background-color: #111; color: #888;")

        # The operator panel sits under the robot view, where the robot's
        # first-person camera will join it (Milestone 7).
        self._operator = QLabel("operator video")
        self._operator.setObjectName("operatorView")
        self._operator.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._operator.setMinimumSize(320, 200)
        self._operator.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self._operator.setStyleSheet("background-color: #111; color: #888;")
        self._intent = RowForm("Operator intent", "intent")
        self._intent.setFixedWidth(_INTENT_PANEL_WIDTH)
        operator_row = QHBoxLayout()
        operator_row.addWidget(self._operator, 1)
        operator_row.addWidget(self._intent)
        self._operator_row = QWidget()
        self._operator_row.setLayout(operator_row)
        self._operator_row.setVisible(session.status().teleop is not None)
        views = QVBoxLayout()
        views.addWidget(self._viewport, 3)
        views.addWidget(self._operator_row, 2)

        root = QVBoxLayout()
        root.addLayout(self._build_run_controls())
        root.addLayout(self._build_disturbance_controls())
        body = QHBoxLayout()
        body.addLayout(views, 1)
        body.addWidget(self._build_side_panel())
        root.addLayout(body, 1)
        container = QWidget()
        container.setLayout(root)
        self.setCentralWidget(container)
        self.resize(1320, 820)

        self._last_tick = time.perf_counter()
        self._timer = QTimer(self)
        self._timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._timer.timeout.connect(self._on_tick)
        self._timer.start(round(1000.0 / frame_rate))
        self._refresh()

    def _build_side_panel(self) -> QWidget:
        self._status_form = QFormLayout()
        self._status_labels: dict[str, QLabel] = {}
        status_box = QGroupBox("Robot status")
        status_box.setLayout(self._status_form)

        self._balance_view = BalanceView()
        balance_layout = QVBoxLayout()
        balance_layout.addWidget(self._balance_view)
        balance_box = QGroupBox("Support polygon (top view, forward up)")
        balance_box.setLayout(balance_layout)

        side = QVBoxLayout()
        side.addWidget(status_box)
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

        controls = QHBoxLayout()
        controls.addWidget(self._run_button)
        controls.addWidget(reset_button)
        controls.addWidget(QLabel("Speed"))
        controls.addWidget(self._speed)
        controls.addSpacing(16)
        controls.addWidget(QLabel("Controller"))
        controls.addWidget(self._mode)
        controls.addSpacing(16)
        controls.addWidget(self._markers)
        controls.addWidget(self._teleop)
        controls.addStretch(1)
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
        controls.addStretch(1)
        return controls

    def _toggle_running(self) -> None:
        if self._session.running:
            self._session.pause()
        else:
            self._session.start()
            self._last_tick = time.perf_counter()
        self._run_button.setText("Pause" if self._session.running else "Start")
        self._refresh()

    def _reset(self) -> None:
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

    def _on_tick(self) -> None:
        now = time.perf_counter()
        self._session.tick(now - self._last_tick)
        self._last_tick = now
        self._refresh()

    def _refresh(self) -> None:
        frame = self._session.render_third_person(show_balance=self._markers.isChecked())
        if frame is not None:
            pixmap = QPixmap.fromImage(to_qimage(frame))
            self._viewport.setPixmap(
                pixmap.scaled(
                    self._viewport.size(),
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )
        status = self._session.status()
        for row in status_rows(status):
            self._show_row(row)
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
        image = draw_pose(image, perception.filtered, self._pose_threshold)
        pixmap = QPixmap.fromImage(to_qimage(image))
        self._operator.setPixmap(
            pixmap.scaled(
                self._operator.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )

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

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802 (Qt override)
        self._timer.stop()
        self._session.close()
        super().closeEvent(event)
