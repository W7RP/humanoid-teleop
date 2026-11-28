"""Demo-video frame layout."""

from __future__ import annotations

import numpy as np

from humanoid_teleop.visualization.video_frame import (
    INSET_BORDER_COLOR,
    INSET_BORDER_PX,
    INSET_MARGIN_PX,
    INSET_WIDTH_FRACTION,
    compose_frame,
)

ROBOT_COLOR = (10, 20, 30)
OPERATOR_COLOR = (200, 100, 0)


def _image(width: int, height: int, color: tuple[int, int, int]) -> np.ndarray:
    return np.full((height, width, 3), color, dtype=np.uint8)


def _all(region: np.ndarray, color: tuple[int, int, int]) -> bool:
    return region.size > 0 and bool(np.all(region == np.array(color, dtype=np.uint8)))


def test_operator_is_inset_bottom_left_at_its_own_aspect_ratio() -> None:
    robot = _image(1280, 720, ROBOT_COLOR)
    frame = compose_frame(robot, _image(640, 480, OPERATOR_COLOR), "")

    inset_w = round(1280 * INSET_WIDTH_FRACTION)
    inset_h = round(inset_w * 480 / 640)
    bottom, left = 720 - INSET_MARGIN_PX, INSET_MARGIN_PX
    top = bottom - inset_h
    assert frame.shape == robot.shape
    assert _all(frame[top:bottom, left : left + inset_w], OPERATOR_COLOR)
    assert _all(frame[top - 1 : top, left : left + inset_w], INSET_BORDER_COLOR)
    assert _all(frame[bottom + INSET_BORDER_PX :, :], ROBOT_COLOR)
    assert _all(frame[: top - INSET_BORDER_PX, :], ROBOT_COLOR)
    assert _all(frame[:, left + inset_w + INSET_BORDER_PX :], ROBOT_COLOR)


def test_robot_image_is_not_modified() -> None:
    robot = _image(320, 180, ROBOT_COLOR)
    compose_frame(robot, _image(64, 48, OPERATOR_COLOR), "operator: WALK")
    assert _all(robot, ROBOT_COLOR)


def test_label_without_an_operator_image_is_drawn_bottom_left() -> None:
    frame = compose_frame(_image(640, 360, ROBOT_COLOR), None, "operator: waiting")
    changed = np.any(frame != np.array(ROBOT_COLOR, dtype=np.uint8), axis=2)
    rows, cols = np.nonzero(changed)
    assert rows.size > 0
    assert rows.min() > 360 / 2 and cols.max() < 640 / 2
