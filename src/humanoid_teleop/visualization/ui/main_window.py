"""Main window: a third-person viewport, run controls and a status panel.

The window owns no robotics logic. Each timer tick it tells the session how
much wall time passed, then displays the rendered frame and status.
"""

from __future__ import annotations

import time

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QCloseEvent, QImage, QPixmap
from PySide6.QtWidgets import (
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

from humanoid_teleop.app.session import SessionStatus, SimulationSession
from humanoid_teleop.visualization.cameras import RgbImage

SPEED_CHOICES = (0.1, 0.25, 0.5, 1.0, 2.0)


def to_qimage(image: RgbImage) -> QImage:
    height, width, _ = image.shape
    # QImage borrows the buffer; copy() detaches it before the array is reused.
    return QImage(image.data, width, height, 3 * width, QImage.Format.Format_RGB888).copy()


STATUS_FIELDS = (
    ("state", "State"),
    ("sim_time", "Sim time"),
    ("rtf", "Real-time factor"),
    ("base_height", "Base height"),
    ("tilt", "Base tilt"),
    ("ground_force", "Ground force (z)"),
    ("posture", "Posture"),
)


class MainWindow(QMainWindow):
    def __init__(self, session: SimulationSession, frame_rate: float) -> None:
        super().__init__()
        self._session = session
        self.setWindowTitle("Humanoid Teleop — Physics Sandbox")

        self._viewport = QLabel("rendering unavailable")
        self._viewport.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._viewport.setMinimumSize(640, 360)
        self._viewport.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self._viewport.setStyleSheet("background-color: #111; color: #888;")

        body = QHBoxLayout()
        body.addWidget(self._viewport, 1)
        side = QVBoxLayout()
        side.addWidget(self._build_status_panel())
        side.addStretch(1)
        body.addLayout(side)

        root = QVBoxLayout()
        root.addLayout(self._build_controls())
        root.addLayout(body, 1)
        container = QWidget()
        container.setLayout(root)
        self.setCentralWidget(container)
        self.resize(1280, 760)

        self._last_tick = time.perf_counter()
        self._timer = QTimer(self)
        self._timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._timer.timeout.connect(self._on_tick)
        self._timer.start(round(1000.0 / frame_rate))
        self._refresh()

    def _build_controls(self) -> QHBoxLayout:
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

        controls = QHBoxLayout()
        controls.addWidget(self._run_button)
        controls.addWidget(reset_button)
        controls.addWidget(QLabel("Speed"))
        controls.addWidget(self._speed)
        controls.addStretch(1)
        return controls

    def _build_status_panel(self) -> QGroupBox:
        self._status_labels: dict[str, QLabel] = {}
        form = QFormLayout()
        for key, title in STATUS_FIELDS:
            label = QLabel("—")
            label.setObjectName(f"status_{key}")
            label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            self._status_labels[key] = label
            form.addRow(title, label)
        box = QGroupBox("Robot status")
        box.setLayout(form)
        box.setFixedWidth(260)
        return box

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

    def _on_tick(self) -> None:
        now = time.perf_counter()
        self._session.tick(now - self._last_tick)
        self._last_tick = now
        self._refresh()

    def _refresh(self) -> None:
        frame = self._session.render_third_person()
        if frame is not None:
            pixmap = QPixmap.fromImage(to_qimage(frame))
            self._viewport.setPixmap(
                pixmap.scaled(
                    self._viewport.size(),
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )
        self._show_status(self._session.status())

    def _show_status(self, status: SessionStatus) -> None:
        labels = self._status_labels
        labels["state"].setText("RUNNING" if status.running else "PAUSED")
        labels["sim_time"].setText(f"{status.sim_time:8.3f} s")
        labels["rtf"].setText(f"{status.real_time_factor:5.2f}")
        labels["base_height"].setText(f"{status.base_height:6.3f} m")
        labels["tilt"].setText(f"{status.base_tilt_deg:6.1f} deg")
        labels["ground_force"].setText(f"{status.ground_force_n:7.1f} N")
        labels["posture"].setText("FALLEN" if status.fallen else "UPRIGHT")
        labels["posture"].setStyleSheet("color: #d33;" if status.fallen else "color: #2a2;")

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802 (Qt override)
        self._timer.stop()
        self._session.close()
        super().closeEvent(event)
