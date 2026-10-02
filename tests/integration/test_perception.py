"""Video -> pose -> filter -> skeleton, on real footage and on synthetic motion."""

from __future__ import annotations

import dataclasses
import math
import time
from pathlib import Path

import numpy as np
import pytest

from humanoid_teleop.__main__ import main
from humanoid_teleop.app.perception_pipeline import (
    PerceptionPipeline,
    PerceptionResult,
    open_pose_source,
)
from humanoid_teleop.app.perception_runner import PerceptionRunner
from humanoid_teleop.common.config import AppConfig
from humanoid_teleop.common.errors import PerceptionError
from humanoid_teleop.perception.pose_estimator import MediaPipePoseEstimator
from humanoid_teleop.perception.synthetic import MOTIONS


def _run(spec: str, config: AppConfig) -> list[PerceptionResult]:
    pipeline = PerceptionPipeline(open_pose_source(spec, config), config, config.filter.kind)
    results = []
    try:
        while (result := pipeline.step()) is not None:
            results.append(result)
    finally:
        pipeline.close()
    return results


def _degrees(results: list[PerceptionResult], angle: str) -> np.ndarray:
    return np.array(
        [math.degrees(getattr(r.skeleton.angles, angle)) for r in results if r.skeleton]
    )


@pytest.mark.mediapipe
def test_upper_body_signer_is_tracked_in_upper_body_mode(
    mediapipe_config: AppConfig, media: Path
) -> None:
    results = _run(str(media / "signer_upper_body.mp4"), mediapipe_config)
    assert len(results) == 90
    assert all(r.raw.detected for r in results)
    assert all(r.skeleton is not None and r.skeleton.torso_mode == "upper" for r in results)
    # The signing (right) arm is bent and raised throughout the clip.
    elbow = _degrees(results, "right_elbow_flexion")
    raised = _degrees(results, "right_shoulder_elevation")
    assert np.nanmin(elbow) > 60.0
    assert np.nanmax(raised) > 80.0


@pytest.mark.mediapipe
def test_squat_shows_up_as_knee_flexion(mediapipe_config: AppConfig, media: Path) -> None:
    results = _run(str(media / "squat_full_body.mp4"), mediapipe_config)
    assert all(r.skeleton is not None and r.skeleton.torso_mode == "full" for r in results)
    # Either knee can drop below the confidence threshold (NaN) for a few frames.
    knee = np.fmax(_degrees(results, "left_knee_flexion"), _degrees(results, "right_knee_flexion"))
    # The clip opens at the end of a previous rep, then: stand, squat, rise.
    standing = int(np.nanargmin(knee[:50]))
    bottom = int(np.nanargmax(knee))
    assert knee[standing] < 15.0
    assert knee[bottom] > 70.0
    assert standing < bottom
    assert knee[-1] < 25.0  # nearly upright again by the clip's last frame


@pytest.mark.mediapipe
def test_no_person_gives_no_pose(mediapipe_config: AppConfig, media: Path) -> None:
    results = _run(str(media / "no_person.mp4"), mediapipe_config)
    assert len(results) == 30
    assert not any(r.raw.detected or r.skeleton for r in results)


@pytest.mark.mediapipe
def test_image_sequence_source(mediapipe_config: AppConfig, media: Path) -> None:
    results = _run(str(media / "signer_frames"), mediapipe_config)
    assert len(results) == 3
    assert all(r.raw.detected for r in results)


def test_missing_model_gives_a_clear_error(file_config: AppConfig, tmp_path: Path) -> None:
    perception = dataclasses.replace(file_config.perception, model_path=tmp_path / "none.task")
    with pytest.raises(PerceptionError, match="fetch-models"):
        MediaPipePoseEstimator(perception)


def test_synthetic_pipeline_tracks_the_true_angles_through_noise(config: AppConfig) -> None:
    noisy = dataclasses.replace(config.synthetic, world_noise=0.01, image_noise=0.003)
    noisy_config = dataclasses.replace(config, synthetic=noisy)
    pipeline = PerceptionPipeline(
        open_pose_source("synthetic:walk", noisy_config), noisy_config, "one_euro"
    )
    truth_fn = MOTIONS["walk"]
    errors = []
    for _ in range(150):
        result = pipeline.step()
        assert result is not None and result.skeleton is not None
        truth = truth_fn(result.raw.timestamp)
        errors.append(result.skeleton.angles.left_knee_flexion - truth.left_knee_flexion)
    pipeline.close()
    assert math.degrees(float(np.sqrt(np.mean(np.square(errors[15:]))))) < 8.0


def test_runner_paces_recorded_sources_and_switches_filters(config: AppConfig) -> None:
    pipeline = PerceptionPipeline(open_pose_source("synthetic:wave", config), config, "none")
    runner = PerceptionRunner(pipeline)
    runner.start()
    try:
        time.sleep(1.0)
        runner.set_filter("exponential")
        time.sleep(0.2)
        stats = runner.stats()
        latest = runner.latest()
    finally:
        runner.stop()
    assert stats.error is None
    # Real-time pacing: about 30 frames per second of wall time, not thousands.
    assert 20 < stats.frames < 45
    assert latest is not None and latest.skeleton is not None
    assert pipeline.filter_kind == "exponential"


def test_runner_reports_the_end_of_a_file(mediapipe_config: AppConfig, media: Path) -> None:
    pipeline = PerceptionPipeline(
        open_pose_source(str(media / "signer_frames"), mediapipe_config), mediapipe_config, "none"
    )
    runner = PerceptionRunner(pipeline)
    runner.start()
    deadline = time.monotonic() + 10.0
    while not runner.stats().finished and time.monotonic() < deadline:
        time.sleep(0.05)
    runner.stop()
    assert runner.stats().finished
    assert runner.stats().frames == 3


def test_pose_cli_headless(config: AppConfig) -> None:
    assert main(["pose", "--headless", "--source", "synthetic:look", "--max-frames", "20"]) == 0
    assert main(["pose", "--headless", "--source", "nowhere.mp4", "--max-frames", "1"]) == 2
