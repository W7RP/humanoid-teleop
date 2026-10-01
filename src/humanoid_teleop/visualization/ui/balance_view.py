"""Top-down plot of the support polygon with COM, DCM and CoP.

The view is centred on the support polygon's centroid and aligned with the
robot's heading: forward is up, left is left.
"""

from __future__ import annotations

import math

from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor, QPainter, QPaintEvent, QPen, QPolygonF
from PySide6.QtWidgets import QWidget

from humanoid_teleop.common.math import FloatArray
from humanoid_teleop.control.balance import BalanceAssessment, CopCommand
from humanoid_teleop.visualization.overlays import COM_COLOR, COP_COLOR, DCM_COLOR

VIEW_SPAN = 0.5  # metres shown across the widget's shorter side
_DOT_RADIUS = 5.0  # px


def _qcolor(rgba: tuple[float, ...]) -> QColor:
    return QColor.fromRgbF(rgba[0], rgba[1], rgba[2], rgba[3])


class BalanceView(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.setMinimumSize(220, 220)
        self._balance: BalanceAssessment | None = None
        self._cop: CopCommand | None = None
        self._heading = 0.0

    def show_balance(
        self, balance: BalanceAssessment | None, cop: CopCommand | None, heading: float
    ) -> None:
        self._balance, self._cop, self._heading = balance, cop, heading
        self.update()

    def _to_screen(self, xy: FloatArray, center: FloatArray) -> QPointF:
        d = xy - center
        # Rotate world offsets into the heading frame: forward up, left left.
        c, s = math.cos(self._heading), math.sin(self._heading)
        forward, left = c * d[0] + s * d[1], -s * d[0] + c * d[1]
        scale = min(self.width(), self.height()) / VIEW_SPAN
        return QPointF(self.width() / 2 - left * scale, self.height() / 2 - forward * scale)

    def _pin_inside(self, point: QPointF) -> tuple[QPointF, bool]:
        """Clamp to the widget edge; the flag says whether it had to."""
        pad = _DOT_RADIUS + 1
        x = min(max(point.x(), pad), self.width() - pad)
        y = min(max(point.y(), pad), self.height() - pad)
        return QPointF(x, y), (x, y) != (point.x(), point.y())

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802 (Qt override)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor("#1b1d22"))
        if self._balance is None:
            painter.setPen(QColor("#888"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "no balance data")
            return
        center = self._balance.support_center
        polygon = self._balance.support_polygon
        if len(polygon):
            painter.setPen(QPen(QColor("#ddd"), 1.5))
            painter.setBrush(QColor(255, 255, 255, 30))
            painter.drawPolygon(QPolygonF([self._to_screen(p, center) for p in polygon]))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        points = [("COM", self._balance.com[:2], COM_COLOR), ("DCM", self._balance.dcm, DCM_COLOR)]
        if self._cop is not None:
            points.append(("CoP", self._cop.applied, COP_COLOR))
        for row, (label, xy, rgba) in enumerate(points):
            color = _qcolor(rgba)
            position, pinned = self._pin_inside(self._to_screen(xy, center))
            # Off-view points are drawn as rings on the edge, toward where they are.
            painter.setPen(QPen(color, 2.0) if pinned else Qt.PenStyle.NoPen)
            painter.setBrush(Qt.BrushStyle.NoBrush if pinned else color)
            painter.drawEllipse(position, _DOT_RADIUS, _DOT_RADIUS)
            painter.setPen(color)
            painter.drawText(8, 16 + 16 * row, label)
        painter.end()
