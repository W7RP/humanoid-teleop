"""Feeding a recording back into a session, step for step.

The operator's raw poses go through a fresh perception pipeline, so filter,
skeleton and intent come out as they did live; each is handed to the
session at the step it was taken then. Every recorded call (mode, push,
drive, ...) is made again at its step. With the same software and config
the robot then moves exactly as it did, which ``compare`` checks.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from humanoid_teleop.app.perception_pipeline import FrameSink, PerceptionPipeline, PerceptionResult
from humanoid_teleop.common.config import AppConfig, FilterKind, as_filter_kind
from humanoid_teleop.common.errors import ConfigError
from humanoid_teleop.perception.pose_source import PoseSample
from humanoid_teleop.perception.pose_types import PoseFrame
from humanoid_teleop.recording import format as fmt
from humanoid_teleop.recording.format import RecordingError


class RecordedPoseSource:
    """The recorded raw poses, in order, without images."""

    def __init__(self, frames: fmt.Frames, name: str) -> None:
        self._frames = frames
        self._index = 0
        self._name = name

    @property
    def description(self) -> str:
        return f"recording: {self._name}"

    @property
    def is_live(self) -> bool:
        return False

    @property
    def frame_rate(self) -> float | None:
        return None

    def upcoming_filter(self) -> FilterKind | None:
        """The filter the next frame went through, or None at the end."""
        if self._index >= len(self._frames):
            return None
        kind = str(self._frames.filter_kind[self._index])
        try:
            return as_filter_kind(kind)
        except ConfigError as exc:
            raise RecordingError(f"frame {self._index}: {exc}") from exc

    def next(self) -> PoseSample | None:
        f, i = self._frames, self._index
        if i >= len(f):
            return None
        self._index += 1
        width, height = (int(v) for v in f.image_size[i])
        pose = PoseFrame(
            timestamp=float(f.timestamp[i]),
            capture_time=float(f.capture_time[i]),
            detected=bool(f.detected[i]),
            image_size=(width, height),
            image_points=f.image_points[i].copy(),
            world_points=f.world_points[i].copy(),
            confidence=f.confidence[i].copy(),
        )
        return PoseSample(pose=pose, frame=None)

    def close(self) -> None:
        self._index = len(self._frames)


class ReplayTeleopInput:
    """Hands the session, at each recorded step, the pose it took then."""

    def __init__(self, recording: fmt.Recording, config: AppConfig) -> None:
        self._source = RecordedPoseSource(recording.frames, recording.directory.name)
        first = self._source.upcoming_filter() or "none"
        self._pipeline = PerceptionPipeline(self._source, config, first)
        self._schedule = {
            e.step: float(e.payload["timestamp"]) for e in recording.events if e.kind == "pose"
        }
        self._latest: PerceptionResult | None = None

    @property
    def description(self) -> str:
        return self._source.description

    def poll(self, sim_time: float, step: int) -> PerceptionResult | None:
        wanted = self._schedule.get(step)
        if wanted is None:
            return None
        while True:
            kind = self._source.upcoming_filter()
            if kind is None:
                raise RecordingError(f"step {step}: pose {wanted} s was never recorded")
            if kind != self._pipeline.filter_kind:
                self._pipeline.set_filter(kind)
            result = self._pipeline.step()
            assert result is not None
            if result.raw.timestamp == wanted:
                self._latest = result
                return result
            if result.raw.timestamp > wanted:
                raise RecordingError(f"step {step}: pose {wanted} s is missing from the frames")

    def latest(self) -> PerceptionResult | None:
        return self._latest

    def restart(self, sink: FrameSink | None) -> None:
        raise RecordingError("a replay cannot be re-recorded from its operator input")

    def close(self) -> None:
        self._pipeline.close()


@dataclass(frozen=True)
class Comparison:
    samples: int  # telemetry samples compared
    exact: bool  # every compared value identical
    max_position_error: float  # largest |qpos| difference (m or rad)
    max_velocity_error: float  # largest |qvel| difference
    first_divergence_step: int | None  # first step where anything differs


def compare(recorded: fmt.Telemetry, replayed: fmt.Telemetry) -> Comparison:
    """Telemetry of a replay against the recording's, sample by sample."""
    n = min(len(recorded.step), len(replayed.step))
    if n == 0:
        raise RecordingError("no telemetry to compare")
    if not np.array_equal(recorded.step[:n], replayed.step[:n]):
        raise RecordingError("telemetry was sampled at different steps")
    a = (recorded.qpos[:n], recorded.qvel[:n], recorded.torque[:n])
    b = (replayed.qpos[:n], replayed.qvel[:n], replayed.torque[:n])
    differs = np.zeros(n, dtype=bool)
    for x, y in zip(a, b, strict=True):
        differs |= np.any(x != y, axis=1)
    first = int(recorded.step[np.argmax(differs)]) if differs.any() else None
    return Comparison(
        samples=n,
        exact=not differs.any() and len(recorded.step) == len(replayed.step),
        max_position_error=float(np.max(np.abs(a[0] - b[0]))),
        max_velocity_error=float(np.max(np.abs(a[1] - b[1]))),
        first_divergence_step=first,
    )
