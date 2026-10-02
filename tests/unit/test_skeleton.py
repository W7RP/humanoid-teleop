"""Skeleton normalization against the synthetic figure's exact joint angles."""

from __future__ import annotations

import dataclasses
import math
from typing import Any

import numpy as np
import pytest

from humanoid_teleop.common.config import AppConfig
from humanoid_teleop.motion.human_skeleton import HumanSkeleton
from humanoid_teleop.motion.normalization import build_skeleton
from humanoid_teleop.perception.pose_types import Landmark, PoseFrame
from humanoid_teleop.perception.synthetic import (
    SHOULDER_HALF_WIDTH,
    TORSO_LENGTH,
    SyntheticBodyPose,
    render_pose,
)

THRESHOLD = 0.5


def _pose(config: AppConfig, **degrees: float) -> PoseFrame:
    """Render the figure with the named joint angles (given in degrees)."""
    radians: dict[str, Any] = {k: math.radians(v) for k, v in degrees.items()}
    return render_pose(SyntheticBodyPose(**radians), config.synthetic, timestamp=0.0)


def _skeleton(config: AppConfig, pose: PoseFrame) -> HumanSkeleton:
    skeleton = build_skeleton(pose, config.skeleton, THRESHOLD)
    assert skeleton is not None
    return skeleton


def _deg(value: float) -> float:
    return math.degrees(value)


@pytest.mark.parametrize(
    ("generator", "measured", "degrees"),
    [
        ("left_elbow_flexion", "left_elbow_flexion", 90.0),
        ("right_elbow_flexion", "right_elbow_flexion", 35.0),
        ("left_knee_flexion", "left_knee_flexion", 80.0),
        ("right_hip_flexion", "right_hip_flexion", 45.0),
        ("left_hip_abduction", "left_hip_abduction", 20.0),
        ("head_yaw", "head_yaw", 30.0),
        ("head_pitch", "head_pitch", -20.0),
        ("torso_pitch", "torso_pitch", 15.0),
        ("torso_roll", "torso_roll", -12.0),
        ("body_yaw", "body_yaw", 40.0),
    ],
)
def test_single_joint_angles_are_recovered_exactly(
    config: AppConfig, generator: str, measured: str, degrees: float
) -> None:
    skeleton = _skeleton(config, _pose(config, **{generator: degrees}))
    assert _deg(getattr(skeleton.angles, measured)) == pytest.approx(degrees, abs=1e-6)


@pytest.mark.parametrize(
    ("generator", "degrees", "elevation", "plane"),
    [
        ("left_shoulder_flexion", 60.0, 60.0, 0.0),
        ("left_shoulder_flexion", 170.0, 170.0, 0.0),  # above the head
        ("right_shoulder_abduction", 90.0, 90.0, 90.0),
        ("right_shoulder_abduction", 150.0, 150.0, 90.0),  # flexion/abduction would say 180
        ("left_shoulder_flexion", -30.0, 30.0, 180.0),  # swung backward
    ],
)
def test_shoulder_elevation_and_plane(
    config: AppConfig, generator: str, degrees: float, elevation: float, plane: float
) -> None:
    side = generator.split("_", 1)[0]
    angles = _skeleton(config, _pose(config, **{generator: degrees})).angles
    assert _deg(getattr(angles, f"{side}_shoulder_elevation")) == pytest.approx(elevation)
    assert _deg(getattr(angles, f"{side}_shoulder_plane")) == pytest.approx(plane, abs=1e-6)


def test_neutral_pose_reads_zero_and_hanging_arm_has_no_plane(config: AppConfig) -> None:
    angles = _skeleton(config, _pose(config)).angles.as_dict()
    planes = {k: v for k, v in angles.items() if k.endswith("_plane")}
    assert all(math.isnan(v) for v in planes.values())
    for name, value in angles.items():
        if name not in planes:
            assert value == pytest.approx(0.0, abs=1e-9), name


def test_body_frame_positions_ignore_turning_and_moving(config: AppConfig) -> None:
    base = _skeleton(config, _pose(config, left_elbow_flexion=70.0))
    moved = render_pose(
        SyntheticBodyPose(
            left_elbow_flexion=math.radians(70.0),
            body_yaw=math.radians(50.0),
            root_offset=(0.4, -0.1, 0.8),
        ),
        config.synthetic,
        0.0,
    )
    turned = _skeleton(config, moved)
    np.testing.assert_allclose(turned.positions, base.positions, atol=1e-9)
    # ... while the camera-relative fields do change.
    assert turned.root_image[0] > base.root_image[0]
    assert turned.torso_image_length < base.torso_image_length  # farther away


def test_proportions_are_measured(config: AppConfig) -> None:
    skeleton = _skeleton(config, _pose(config))
    assert skeleton.shoulder_width == pytest.approx(2 * SHOULDER_HALF_WIDTH)
    assert skeleton.torso_length == pytest.approx(TORSO_LENGTH)
    np.testing.assert_allclose(skeleton.position(Landmark.LEFT_SHOULDER)[1:], [0.19, 0.5])


def test_low_confidence_landmarks_make_their_angles_unknown(config: AppConfig) -> None:
    pose = _pose(config, right_elbow_flexion=50.0)
    confidence = pose.confidence.copy()
    confidence[Landmark.RIGHT_WRIST] = 0.1
    skeleton = _skeleton(config, dataclasses.replace(pose, confidence=confidence))
    assert math.isnan(skeleton.angles.right_elbow_flexion)
    assert math.isnan(skeleton.limbs.right_forearm[0])
    assert skeleton.angles.left_elbow_flexion == pytest.approx(0.0, abs=1e-9)


def test_hidden_hips_switch_to_the_upper_body_frame(config: AppConfig) -> None:
    pose = _pose(config, right_elbow_flexion=95.0, torso_roll=10.0)
    confidence = pose.confidence.copy()
    lower = [
        lm for lm in Landmark if lm.name.split("_")[-1] in {"HIP", "KNEE", "ANKLE", "HEEL", "TOE"}
    ]
    confidence[lower] = 0.0
    skeleton = _skeleton(config, dataclasses.replace(pose, confidence=confidence))
    assert skeleton.torso_mode == "upper"
    assert math.isnan(skeleton.angles.torso_pitch)  # not observable without hips
    assert math.isnan(skeleton.angles.left_knee_flexion)
    # Arm angles don't need the hips.
    assert _deg(skeleton.angles.right_elbow_flexion) == pytest.approx(95.0)
    # Roll comes from the shoulder line instead, which tilts with the torso.
    assert _deg(skeleton.angles.torso_roll) == pytest.approx(10.0, abs=1.0)


def test_no_skeleton_without_shoulders_or_detection(config: AppConfig) -> None:
    pose = _pose(config)
    confidence = pose.confidence.copy()
    confidence[Landmark.LEFT_SHOULDER] = 0.2
    assert (
        build_skeleton(dataclasses.replace(pose, confidence=confidence), config.skeleton, THRESHOLD)
        is None
    )
    missing = PoseFrame.missing(0.0, 0.0, (640, 480))
    assert build_skeleton(missing, config.skeleton, THRESHOLD) is None


def test_velocities_come_from_the_previous_skeleton(config: AppConfig) -> None:
    first = build_skeleton(_pose(config), config.skeleton, THRESHOLD)
    later = render_pose(
        SyntheticBodyPose(left_knee_flexion=math.radians(30.0)), config.synthetic, 0.1
    )
    second = build_skeleton(later, config.skeleton, THRESHOLD, previous=first)
    assert first is not None and first.velocities is None
    assert second is not None and second.velocities is not None
    ankle_speed = np.linalg.norm(second.velocities[Landmark.LEFT_ANKLE])
    # The ankle swings 2 * 0.42 * sin(15 deg) = 0.217 m in 0.1 s.
    assert ankle_speed == pytest.approx(2 * 0.42 * math.sin(math.radians(15.0)) / 0.1)
    np.testing.assert_allclose(second.velocities[Landmark.LEFT_SHOULDER], 0.0, atol=1e-9)
