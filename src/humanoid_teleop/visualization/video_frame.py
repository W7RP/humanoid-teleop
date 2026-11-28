"""Demo-video frames: the robot view with the operator inset (pure functions, no UI toolkit)."""

from __future__ import annotations

import cv2

from humanoid_teleop.perception.video_source import RgbImage

INSET_WIDTH_FRACTION = 0.3  # of the robot view's width
INSET_MARGIN_PX = 16
INSET_BORDER_PX = 2
INSET_BORDER_COLOR = (235, 235, 235)  # RGB
LABEL_COLOR = (255, 255, 255)
LABEL_SHADOW_COLOR = (0, 0, 0)
LABEL_FONT = cv2.FONT_HERSHEY_SIMPLEX
LABEL_SCALE_PER_PX = 1.0 / 900  # font scale per pixel of robot-view height
LABEL_GAP_PX = 8


def compose_frame(robot: RgbImage, operator: RgbImage | None, label: str) -> RgbImage:
    """``robot`` with ``operator`` scaled into its lower-left corner and ``label`` above it.

    The operator image keeps its aspect ratio at ``INSET_WIDTH_FRACTION`` of
    the robot view's width. With no operator image (before the first pose)
    only the label is drawn. Returns a new image the size of ``robot``.
    """
    frame = robot.copy()
    height, width = frame.shape[:2]
    label_bottom = height - INSET_MARGIN_PX
    if operator is not None:
        inset_w = round(width * INSET_WIDTH_FRACTION)
        inset_h = round(inset_w * operator.shape[0] / operator.shape[1])
        inset = cv2.resize(operator, (inset_w, inset_h), interpolation=cv2.INTER_AREA)
        bottom = height - INSET_MARGIN_PX
        top, left = bottom - inset_h, INSET_MARGIN_PX
        border = INSET_BORDER_PX
        frame[top - border : bottom + border, left - border : left + inset_w + border] = (
            INSET_BORDER_COLOR
        )
        frame[top:bottom, left : left + inset_w] = inset
        label_bottom = top - border - LABEL_GAP_PX
    if label:
        _draw_label(frame, label, (INSET_MARGIN_PX, label_bottom))
    return frame


def _draw_label(frame: RgbImage, text: str, bottom_left: tuple[int, int]) -> None:
    scale = frame.shape[0] * LABEL_SCALE_PER_PX
    thickness = max(1, round(2 * scale))
    x, y = bottom_left
    cv2.putText(frame, text, (x + 1, y + 1), LABEL_FONT, scale, LABEL_SHADOW_COLOR, thickness + 1)
    cv2.putText(frame, text, (x, y), LABEL_FONT, scale, LABEL_COLOR, thickness, cv2.LINE_AA)
