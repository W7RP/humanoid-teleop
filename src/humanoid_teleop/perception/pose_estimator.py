"""Pose estimation: images in, ``PoseFrame``s out.

MediaPipe types stay inside this module; the rest of the code base only sees
``PoseFrame``.
"""

from __future__ import annotations

import hashlib
import logging
import urllib.request
from pathlib import Path
from typing import Protocol

import numpy as np

from humanoid_teleop.common.config import PerceptionConfig
from humanoid_teleop.common.errors import PerceptionError
from humanoid_teleop.common.logging import fields
from humanoid_teleop.perception.pose_types import Landmark, PoseFrame
from humanoid_teleop.perception.video_source import VideoFrame

log = logging.getLogger(__name__)

# Our landmark -> index in MediaPipe's 33-point BlazePose topology.
MEDIAPIPE_INDEX: dict[Landmark, int] = {
    Landmark.NOSE: 0,
    Landmark.LEFT_EYE: 2,
    Landmark.RIGHT_EYE: 5,
    Landmark.LEFT_EAR: 7,
    Landmark.RIGHT_EAR: 8,
    Landmark.LEFT_SHOULDER: 11,
    Landmark.RIGHT_SHOULDER: 12,
    Landmark.LEFT_ELBOW: 13,
    Landmark.RIGHT_ELBOW: 14,
    Landmark.LEFT_WRIST: 15,
    Landmark.RIGHT_WRIST: 16,
    Landmark.LEFT_HAND: 19,
    Landmark.RIGHT_HAND: 20,
    Landmark.LEFT_HIP: 23,
    Landmark.RIGHT_HIP: 24,
    Landmark.LEFT_KNEE: 25,
    Landmark.RIGHT_KNEE: 26,
    Landmark.LEFT_ANKLE: 27,
    Landmark.RIGHT_ANKLE: 28,
    Landmark.LEFT_HEEL: 29,
    Landmark.RIGHT_HEEL: 30,
    Landmark.LEFT_TOE: 31,
    Landmark.RIGHT_TOE: 32,
}
_MP_ORDER = np.array([MEDIAPIPE_INDEX[landmark] for landmark in Landmark])


class PoseEstimator(Protocol):
    def estimate(self, frame: VideoFrame) -> PoseFrame: ...

    def close(self) -> None: ...


class MediaPipePoseEstimator:
    """MediaPipe Pose Landmarker in video mode (tracks between frames)."""

    def __init__(self, config: PerceptionConfig) -> None:
        # Imported lazily: MediaPipe is heavy and unused by simulation-only commands.
        from mediapipe.tasks.python import BaseOptions, vision

        if not config.model_path.is_file():
            raise PerceptionError(
                f"pose model not found at {config.model_path}; "
                "run `python -m humanoid_teleop fetch-models`"
            )
        options = vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(config.model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=config.min_detection_confidence,
            min_pose_presence_confidence=config.min_presence_confidence,
            min_tracking_confidence=config.min_tracking_confidence,
        )
        try:
            self._landmarker = vision.PoseLandmarker.create_from_options(options)
        except (RuntimeError, ValueError) as exc:
            raise PerceptionError(f"could not create MediaPipe pose landmarker: {exc}") from exc
        self._last_ms = -1
        log.info("pose estimator ready", extra=fields(model=config.model_path.name))

    def estimate(self, frame: VideoFrame) -> PoseFrame:
        import mediapipe as mp

        # VIDEO mode requires strictly increasing integer millisecond timestamps.
        timestamp_ms = max(round(frame.timestamp * 1000.0), self._last_ms + 1)
        self._last_ms = timestamp_ms
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(frame.image))
        result = self._landmarker.detect_for_video(image, timestamp_ms)
        if not result.pose_landmarks:
            return PoseFrame.missing(frame.timestamp, frame.capture_time, frame.size)
        image_landmarks = result.pose_landmarks[0]
        world_landmarks = result.pose_world_landmarks[0]
        image_points = np.array([[p.x, p.y] for p in image_landmarks])[_MP_ORDER]
        world_points = np.array([[p.x, p.y, p.z] for p in world_landmarks])[_MP_ORDER]
        # Visibility: likely visible (not occluded); presence: likely in frame.
        confidence = np.array(
            [min(p.visibility or 0.0, p.presence or 0.0) for p in image_landmarks]
        )[_MP_ORDER]
        return PoseFrame(
            timestamp=frame.timestamp,
            capture_time=frame.capture_time,
            detected=True,
            image_size=frame.size,
            image_points=image_points,
            world_points=world_points,
            confidence=np.clip(confidence, 0.0, 1.0),
        )

    def close(self) -> None:
        self._landmarker.close()


def fetch_model(config: PerceptionConfig) -> Path:
    """Download the pose model if needed and verify its checksum."""
    path = config.model_path
    if path.is_file() and _sha256(path) == config.model_sha256:
        log.info("pose model present", extra=fields(path=path))
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    log.info("downloading pose model", extra=fields(url=config.model_url))
    partial = path.with_suffix(path.suffix + ".part")
    with urllib.request.urlopen(config.model_url) as response:
        partial.write_bytes(response.read())
    digest = _sha256(partial)
    if digest != config.model_sha256:
        partial.unlink()
        raise PerceptionError(
            f"pose model checksum mismatch: expected {config.model_sha256}, got {digest}"
        )
    partial.replace(path)
    log.info("pose model saved", extra=fields(path=path))
    return path


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
