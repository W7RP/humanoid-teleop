from __future__ import annotations

import numpy as np

from humanoid_teleop.perception.pose_estimator import MEDIAPIPE_INDEX
from humanoid_teleop.perception.pose_types import (
    BONES,
    NUM_LANDMARKS,
    Landmark,
    PoseFrame,
    is_left,
    is_right,
    side_landmark,
)
from humanoid_teleop.visualization.pose_overlay import draw_pose


def test_mediapipe_mapping_covers_every_landmark_once() -> None:
    assert set(MEDIAPIPE_INDEX) == set(Landmark)
    assert len(set(MEDIAPIPE_INDEX.values())) == NUM_LANDMARKS
    # Sides must match: MediaPipe's left landmarks have odd indices 11..31, plus eyes/ears.
    for landmark, index in MEDIAPIPE_INDEX.items():
        if is_left(landmark) and index >= 11:
            assert index % 2 == 1, landmark


def test_bones_connect_same_side_or_centre() -> None:
    for a, b in BONES:
        assert not (is_left(a) and is_right(b)) or {a, b} <= {
            Landmark.LEFT_SHOULDER,
            Landmark.RIGHT_SHOULDER,
            Landmark.LEFT_HIP,
            Landmark.RIGHT_HIP,
        }


def test_side_landmark_lookup() -> None:
    assert side_landmark("left", "elbow") is Landmark.LEFT_ELBOW


def test_missing_pose_has_no_confidence() -> None:
    pose = PoseFrame.missing(1.0, 2.0, (640, 480))
    assert not pose.detected
    assert pose.mean_confidence == 0.0
    assert np.all(np.isnan(pose.world_points))


def test_draw_pose_draws_detected_poses_only() -> None:
    image = np.zeros((120, 160, 3), np.uint8)
    pose = PoseFrame(
        timestamp=0.0,
        capture_time=0.0,
        detected=True,
        image_size=(160, 120),
        image_points=np.random.default_rng(0).uniform(0.2, 0.8, (NUM_LANDMARKS, 2)),
        world_points=np.zeros((NUM_LANDMARKS, 3)),
        confidence=np.ones(NUM_LANDMARKS),
    )
    drawn = draw_pose(image, pose, 0.5)
    assert drawn.any()
    assert not image.any()  # the input is not modified
    assert not draw_pose(image, PoseFrame.missing(0, 0, (160, 120)), 0.5).any()
