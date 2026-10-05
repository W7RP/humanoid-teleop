"""Perception pipeline: pose source -> temporal filter -> skeleton -> intent."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass

from humanoid_teleop.common.config import AppConfig, FilterKind
from humanoid_teleop.motion.human_skeleton import HumanSkeleton
from humanoid_teleop.motion.intent import IntentFrame, IntentRecognizer
from humanoid_teleop.motion.normalization import build_skeleton
from humanoid_teleop.perception.pose_estimator import MediaPipePoseEstimator
from humanoid_teleop.perception.pose_source import EstimatedPoseSource, PoseSample, PoseSource
from humanoid_teleop.perception.pose_types import PoseFrame
from humanoid_teleop.perception.scenario import scenario_pose
from humanoid_teleop.perception.synthetic import SyntheticPoseSource
from humanoid_teleop.perception.temporal_filter import PoseFilter, make_filter
from humanoid_teleop.perception.video_source import open_video_source

SYNTHETIC_PREFIX = "synthetic:"


def open_pose_source(spec: str, config: AppConfig) -> PoseSource:
    """A synthetic source, or a video source run through MediaPipe."""
    if spec.startswith(SYNTHETIC_PREFIX):
        name = spec.removeprefix(SYNTHETIC_PREFIX)
        if name == "scenario":
            return SyntheticPoseSource(name, config.synthetic, motion_function=scenario_pose)
        return SyntheticPoseSource(name, config.synthetic)
    perception = config.perception
    video = open_video_source(spec, perception.image_sequence_fps, perception.loop_files)
    try:
        estimator = MediaPipePoseEstimator(perception)
    except Exception:
        video.close()
        raise
    return EstimatedPoseSource(video, estimator)


@dataclass(frozen=True)
class PerceptionResult:
    sample: PoseSample  # raw estimate (and image, if any)
    filtered: PoseFrame
    skeleton: HumanSkeleton | None
    intent: IntentFrame
    processing_time: float  # s spent estimating, filtering and normalizing this frame
    latency: float  # s from frame capture to skeleton ready

    @property
    def raw(self) -> PoseFrame:
        return self.sample.pose


# Receives each raw frame and the filter kind it is about to go through.
FrameSink = Callable[[PoseFrame, FilterKind], None]


class PerceptionPipeline:
    def __init__(self, source: PoseSource, config: AppConfig, filter_kind: FilterKind) -> None:
        self._source = source
        self._config = config
        self._filter_kind = filter_kind
        self._filter = self._make_filter(filter_kind)
        self._skeleton: HumanSkeleton | None = None
        self._intent = self._make_intent()
        self._sink: FrameSink | None = None

    @property
    def source(self) -> PoseSource:
        return self._source

    @property
    def filter_kind(self) -> FilterKind:
        return self._filter_kind

    def set_filter(self, kind: FilterKind) -> None:
        self._filter_kind = kind
        self._filter = self._make_filter(kind)

    def restart(self, sink: FrameSink | None) -> None:
        """Forget all history (filter, skeleton, intent) and hand every raw frame
        from now on to ``sink`` with the filter it went through. A recording
        starts here, so a replay can rebuild the same outputs from its frames."""
        self._filter = self._make_filter(self._filter_kind)
        self._skeleton = None
        self._intent = self._make_intent()
        self._sink = sink

    def recenter(self) -> None:
        """Re-learn the operator's neutral spot (strafe reference)."""
        self._intent.recenter()

    def step(self) -> PerceptionResult | None:
        started = time.monotonic()
        sample = self._source.next()
        if sample is None:
            return None
        if self._sink is not None:
            self._sink(sample.pose, self._filter_kind)
        filtered = self._filter.update(sample.pose)
        self._skeleton = build_skeleton(
            filtered,
            self._config.skeleton,
            self._config.perception.landmark_confidence_threshold,
            previous=self._skeleton,
        )
        intent = self._intent.update(self._skeleton, sample.pose.timestamp)
        now = time.monotonic()
        return PerceptionResult(
            sample=sample,
            filtered=filtered,
            skeleton=self._skeleton,
            intent=intent,
            processing_time=now - started,
            latency=now - sample.pose.capture_time,
        )

    def close(self) -> None:
        self._source.close()

    def _make_intent(self) -> IntentRecognizer:
        c = self._config
        return IntentRecognizer(c.intent, c.gait, c.perception.landmark_confidence_threshold)

    def _make_filter(self, kind: FilterKind) -> PoseFilter:
        threshold = self._config.perception.landmark_confidence_threshold
        return make_filter(kind, self._config.filter, threshold)
