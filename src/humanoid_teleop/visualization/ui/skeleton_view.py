"""Orthographic views of the normalized skeleton in its own body frame.

Front view: the person's left on the right of the panel (as seen facing
them), up is up. Side view: forward to the right, up is up. Because the
frame is the body's, the figure stays put when the person turns or moves;
only posture changes it.
"""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor, QPainter, QPaintEvent, QPen
from PySide6.QtWidgets import QWidget

from humanoid_teleop.motion.human_skeleton import HumanSkeleton
from humanoid_teleop.perception.pose_types import BONES
from humanoid_teleop.visualization.pose_overlay import bone_color

VIEW_HEIGHT = 2.2  # metres shown vertically in each panel


class SkeletonView(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.setMinimumSize(300, 220)
        self._skeleton: HumanSkeleton | None = None
        self._threshold = 0.5

    def show_skeleton(self, skeleton: HumanSkeleton | None, threshold: float) -> None:
        self._skeleton, self._threshold = skeleton, threshold
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802 (Qt override)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor("#1b1d22"))
        half = self.width() / 2
        painter.setPen(QColor("#555"))
        painter.drawLine(QPointF(half, 0), QPointF(half, self.height()))
        painter.setPen(QColor("#999"))
        painter.drawText(8, 16, "front")
        painter.drawText(int(half) + 8, 16, "side (forward →)")
        skeleton = self._skeleton
        if skeleton is None:
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "no skeleton")
            painter.end()
            return
        self._draw(painter, skeleton, 0.0, half, axes=(1, 2))  # left (y) right, up (z) up
        self._draw(painter, skeleton, half, half, axes=(0, 2))  # forward (x) right, up up
        held = " (held)" if skeleton.stale else ""
        painter.drawText(8, self.height() - 8, f"torso: {skeleton.torso_mode}{held}")
        painter.end()

    def _draw(
        self,
        painter: QPainter,
        skeleton: HumanSkeleton,
        left: float,
        width: float,
        axes: tuple[int, int],
    ) -> None:
        scale = self.height() / VIEW_HEIGHT
        p = skeleton.positions
        trusted = skeleton.confidence >= self._threshold
        # Centre vertically on what is visible: the whole body, or just the
        # upper body when the hips and legs are out of view.
        visible_z = p[trusted, 2] if trusted.any() else np.zeros(1)
        middle = (float(visible_z.min()) + float(visible_z.max())) / 2
        origin = QPointF(left + width / 2, self.height() / 2 + middle * scale)

        def screen(i: int) -> QPointF:
            return QPointF(origin.x() + p[i, axes[0]] * scale, origin.y() - p[i, axes[1]] * scale)

        for a, b in BONES:
            if not (trusted[a] and trusted[b]):
                continue
            painter.setPen(QPen(QColor(*bone_color(a, b)), 2.5))
            painter.drawLine(screen(a), screen(b))
