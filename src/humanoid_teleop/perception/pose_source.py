"""Pose sources: anything that yields poses over time.

A camera or file source runs frames through an estimator; the synthetic
source generates poses directly. Downstream code sees the same interface.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from humanoid_teleop.perception.pose_estimator import PoseEstimator
from humanoid_teleop.perception.pose_types import PoseFrame
from humanoid_teleop.perception.video_source import VideoFrame, VideoSource


@dataclass(frozen=True)
class PoseSample:
    pose: PoseFrame
    frame: VideoFrame | None  # the image the pose came from, if there is one


class PoseSource(Protocol):
    @property
    def description(self) -> str: ...

    @property
    def is_live(self) -> bool: ...

    @property
    def frame_rate(self) -> float | None: ...

    def next(self) -> PoseSample | None:
        """The next sample, or None when the source is exhausted."""
        ...

    def close(self) -> None: ...


class EstimatedPoseSource:
    """A video source whose frames go through a pose estimator."""

    def __init__(self, video: VideoSource, estimator: PoseEstimator) -> None:
        self._video = video
        self._estimator = estimator

    @property
    def description(self) -> str:
        return self._video.description

    @property
    def is_live(self) -> bool:
        return self._video.is_live

    @property
    def frame_rate(self) -> float | None:
        return self._video.frame_rate

    def next(self) -> PoseSample | None:
        frame = self._video.read()
        if frame is None:
            return None
        return PoseSample(self._estimator.estimate(frame), frame)

    def close(self) -> None:
        self._video.close()
        self._estimator.close()
