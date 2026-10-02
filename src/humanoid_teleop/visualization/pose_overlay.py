"""Drawing detected poses onto images (pure functions, no UI toolkit)."""

from __future__ import annotations

import cv2
import numpy as np

from humanoid_teleop.perception.pose_types import BONES, Landmark, PoseFrame, is_left, is_right
from humanoid_teleop.perception.video_source import RgbImage

# RGB. The person's left is blue and right is orange, whichever side of the
# image they appear on.
LEFT_COLOR = (70, 140, 255)
RIGHT_COLOR = (255, 150, 40)
CENTER_COLOR = (235, 235, 235)
RAW_COLOR = (150, 150, 150)
LOW_CONFIDENCE_COLOR = (230, 50, 50)
CANVAS_COLOR = (24, 26, 30)


def blank_canvas(width: int, height: int) -> RgbImage:
    """Background for sources without images (the synthetic source)."""
    return np.full((height, width, 3), CANVAS_COLOR, dtype=np.uint8)


def bone_color(a: Landmark, b: Landmark) -> tuple[int, int, int]:
    """Left-side bones blue, right-side orange, the rest (torso, face) light grey."""
    if is_left(a) and is_left(b):
        return LEFT_COLOR
    if is_right(a) and is_right(b):
        return RIGHT_COLOR
    return CENTER_COLOR


def draw_pose(
    image: RgbImage,
    pose: PoseFrame,
    confidence_threshold: float,
    raw_style: bool = False,
) -> RgbImage:
    """A copy of ``image`` with the pose drawn on it.

    Bones are coloured by side; joints below the confidence threshold are drawn
    as red rings. ``raw_style`` draws thin grey lines, for overlaying the
    unfiltered estimate under the filtered one.
    """
    canvas = image.copy()
    if not pose.detected:
        return canvas
    height, width = canvas.shape[:2]
    scale = max(1, round(min(width, height) / 240))
    points = np.round(pose.image_points * np.array([width, height])).astype(int)
    trusted = pose.confidence >= confidence_threshold
    for a, b in BONES:
        if not (trusted[a] and trusted[b]):
            continue
        color = RAW_COLOR if raw_style else bone_color(a, b)
        thickness = scale if raw_style else 2 * scale
        cv2.line(canvas, tuple(points[a]), tuple(points[b]), color, thickness, cv2.LINE_AA)
    if raw_style:
        return canvas
    for landmark in Landmark:
        center = tuple(points[landmark])
        if trusted[landmark]:
            cv2.circle(canvas, center, 2 * scale, CENTER_COLOR, -1, cv2.LINE_AA)
        else:
            cv2.circle(canvas, center, 3 * scale, LOW_CONFIDENCE_COLOR, scale, cv2.LINE_AA)
    return canvas
