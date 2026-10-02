from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from humanoid_teleop.common.config import AppConfig
from humanoid_teleop.common.errors import SourceError
from humanoid_teleop.perception.pose_types import Landmark
from humanoid_teleop.perception.synthetic import (
    MOTIONS,
    SyntheticBodyPose,
    SyntheticPoseSource,
    render_pose,
)


def test_neutral_figure_is_centred_and_upright(config: AppConfig) -> None:
    pose = render_pose(SyntheticBodyPose(), config.synthetic, 0.0)
    hips = (pose.image_points[Landmark.LEFT_HIP] + pose.image_points[Landmark.RIGHT_HIP]) / 2
    np.testing.assert_allclose(hips, [0.5, 0.5])
    # Facing the camera: the person's left appears on the image's right, head up.
    assert (
        pose.image_points[Landmark.LEFT_SHOULDER, 0] > pose.image_points[Landmark.RIGHT_SHOULDER, 0]
    )
    assert pose.image_points[Landmark.NOSE, 1] < pose.image_points[Landmark.LEFT_HIP, 1]
    assert pose.world_points[Landmark.NOSE, 2] < 0.0  # nose is closer to the camera


@pytest.mark.parametrize("motion", sorted(MOTIONS))
def test_every_motion_yields_finite_poses(config: AppConfig, motion: str) -> None:
    source = SyntheticPoseSource(motion, config.synthetic, duration=2.0)
    samples = []
    while (sample := source.next()) is not None:
        samples.append(sample)
    assert len(samples) == round(2.0 * config.synthetic.frame_rate) + 1
    assert all(np.all(np.isfinite(s.pose.world_points)) for s in samples)
    assert samples[1].pose.timestamp == pytest.approx(1 / config.synthetic.frame_rate)


def test_noise_is_seeded_and_has_the_configured_size(config: AppConfig) -> None:
    noisy = dataclasses.replace(config.synthetic, world_noise=0.01, image_noise=0.001)

    def run() -> np.ndarray:
        source = SyntheticPoseSource("idle", noisy, duration=3.0)
        clean = SyntheticPoseSource("idle", config.synthetic, duration=3.0)
        diffs = []
        while (sample := source.next()) is not None:
            reference = clean.next()
            assert reference is not None
            diffs.append(sample.pose.world_points - reference.pose.world_points)
        return np.array(diffs)

    first, second = run(), run()
    np.testing.assert_array_equal(first, second)
    assert np.std(first) == pytest.approx(0.01, rel=0.05)


def test_unknown_motion_is_rejected(config: AppConfig) -> None:
    with pytest.raises(SourceError, match="unknown synthetic motion"):
        SyntheticPoseSource("moonwalk", config.synthetic)
