"""Pose window: the human side of the system, not yet connected to the robot.

Shows the source video (or a blank canvas for synthetic poses) with the
filtered skeleton drawn on it, the raw estimate underneath if wanted, the
normalized body-frame skeleton, joint angles and pipeline statistics.
"""

from __future__ import annotations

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
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from humanoid_teleop.app.perception_runner import PerceptionRunner
from humanoid_teleop.common.config import FILTER_KINDS, FilterKind, as_filter_kind
from humanoid_teleop.visualization.pose_overlay import blank_canvas, draw_pose
from humanoid_teleop.visualization.ui.pose_format import angle_rows, stats_rows
from humanoid_teleop.visualization.ui.qt_images import to_qimage
from humanoid_teleop.visualization.ui.skeleton_view import SkeletonView

_SIDE_PANEL_WIDTH = 340


class _Form(QGroupBox):
    """A titled form whose rows are created on first use and updated in place."""

    def __init__(self, title: str, prefix: str) -> None:
        super().__init__(title)
        self._prefix = prefix
        self._layout = QFormLayout()
        self.setLayout(self._layout)
        self._labels: dict[str, QLabel] = {}

    def show_rows(self, rows: list[tuple[str, str]]) -> None:
        for title, text in rows:
            label = self._labels.get(title)
            if label is None:
                label = QLabel()
                label.setObjectName(f"{self._prefix}_{title}")
                label.setWordWrap(True)
                self._labels[title] = label
                self._layout.addRow(title, label)
            label.setText(text)


class PoseWindow(QMainWindow):
    def __init__(
        self,
        runner: PerceptionRunner,
        *,
        description: str,
        filter_kind: FilterKind,
        canvas_size: tuple[int, int],
        confidence_threshold: float,
        frame_rate: float,
    ) -> None:
        super().__init__()
        self._runner = runner
        self._description = description
        self._filter_kind = filter_kind
        self._canvas_size = canvas_size
        self._threshold = confidence_threshold
        self.setWindowTitle(f"Humanoid Teleop — Human Pose ({description})")

        self._video = QLabel("waiting for frames…")
        self._video.setObjectName("poseVideo")
        self._video.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._video.setMinimumSize(480, 360)
        self._video.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self._video.setStyleSheet("background-color: #111; color: #888;")

        body = QHBoxLayout()
        body.addWidget(self._video, 1)
        body.addWidget(self._build_side_panel())
        root = QVBoxLayout()
        root.addLayout(self._build_controls(filter_kind))
        root.addLayout(body, 1)
        container = QWidget()
        container.setLayout(root)
        self.setCentralWidget(container)
        self.resize(1280, 820)

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._refresh)
        self._timer.start(round(1000.0 / frame_rate))
        self._refresh()

    def _build_controls(self, filter_kind: FilterKind) -> QHBoxLayout:
        self._filter = QComboBox()
        self._filter.setObjectName("filterCombo")
        self._filter.addItems(list(FILTER_KINDS))
        self._filter.setCurrentText(filter_kind)
        self._filter.currentTextChanged.connect(self._filter_changed)
        self._show_raw = QCheckBox("Show raw estimate")
        self._show_raw.setChecked(True)
        self._mirror = QCheckBox("Mirror (selfie view)")
        controls = QHBoxLayout()
        controls.addWidget(QLabel("Filter"))
        controls.addWidget(self._filter)
        controls.addWidget(self._show_raw)
        controls.addWidget(self._mirror)
        controls.addStretch(1)
        return controls

    def _build_side_panel(self) -> QWidget:
        self._skeleton_view = SkeletonView()
        self._angles = _Form("Joint angles", "angle")
        self._stats = _Form("Pipeline", "stat")
        side = QVBoxLayout()
        side.addWidget(self._skeleton_view, 1)
        side.addWidget(self._angles)
        side.addWidget(self._stats)
        panel = QWidget()
        panel.setLayout(side)
        panel.setFixedWidth(_SIDE_PANEL_WIDTH)
        return panel

    def _filter_changed(self, kind: str) -> None:
        self._filter_kind = as_filter_kind(kind)
        self._runner.set_filter(self._filter_kind)

    def _refresh(self) -> None:
        result = self._runner.latest()
        stats = self._runner.stats()
        self._stats.show_rows(stats_rows(self._description, self._filter_kind, stats, result))
        if result is None:
            self._angles.show_rows(angle_rows(None))
            return
        frame = result.sample.frame
        image = frame.image if frame is not None else blank_canvas(*self._canvas_size)
        if self._show_raw.isChecked():
            image = draw_pose(image, result.raw, self._threshold, raw_style=True)
        image = draw_pose(image, result.filtered, self._threshold)
        if self._mirror.isChecked():
            image = image[:, ::-1].copy()
        pixmap = QPixmap.fromImage(to_qimage(image))
        self._video.setPixmap(
            pixmap.scaled(
                self._video.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )
        skeleton = result.skeleton
        self._skeleton_view.show_skeleton(skeleton, self._threshold)
        self._angles.show_rows(angle_rows(None if skeleton is None else skeleton.angles))

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802 (Qt override)
        self._timer.stop()
        self._runner.stop()
        super().closeEvent(event)
