"""Runs the perception pipeline on a background thread.

Pose estimation takes tens of milliseconds per frame, which would stall a UI
thread. The runner keeps only the latest result: consumers always see the
freshest pose, never a backlog. Recorded sources (files, image sequences,
synthetic) are paced to their own timestamps so they play at real speed.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass

from humanoid_teleop.app.perception_pipeline import (
    FrameSink,
    PerceptionPipeline,
    PerceptionResult,
)
from humanoid_teleop.common.config import FilterKind
from humanoid_teleop.common.logging import fields

log = logging.getLogger(__name__)

_STATS_SMOOTHING = 0.1  # per frame, for the displayed rates


@dataclass(frozen=True)
class RunnerStats:
    frames: int
    frame_rate: float  # processed frames per second (smoothed)
    processing_ms: float  # per frame (smoothed)
    latency_ms: float  # capture to skeleton (smoothed)
    detection_rate: float  # fraction of recent frames with a detected pose (smoothed)
    finished: bool
    error: str | None


class PerceptionRunner:
    def __init__(self, pipeline: PerceptionPipeline) -> None:
        self._pipeline = pipeline
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._latest: PerceptionResult | None = None
        self._pending_filter: FilterKind | None = None
        self._pending_restart: tuple[FrameSink | None] | None = None
        self._restarts = 0  # restarts applied on the perception thread
        self._frames = 0
        self._rate = self._processing = self._latency = 0.0
        self._detection = 0.0
        self._finished = False
        self._error: str | None = None
        self._thread = threading.Thread(target=self._run, name="perception", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=5.0)
        self._pipeline.close()

    def latest(self) -> PerceptionResult | None:
        with self._lock:
            return self._latest

    def set_filter(self, kind: FilterKind) -> None:
        with self._lock:
            self._pending_filter = kind

    def restart(self, sink: FrameSink | None) -> int:
        """``PerceptionPipeline.restart``, applied on the perception thread before
        its next frame. Returns the ``restarts`` count that marks it applied."""
        with self._lock:
            self._pending_restart = (sink,)
            return self._restarts + 1

    @property
    def restarts(self) -> int:
        with self._lock:
            return self._restarts

    def stats(self) -> RunnerStats:
        with self._lock:
            return RunnerStats(
                frames=self._frames,
                frame_rate=self._rate,
                processing_ms=1000.0 * self._processing,
                latency_ms=1000.0 * self._latency,
                detection_rate=self._detection,
                finished=self._finished,
                error=self._error,
            )

    def _run(self) -> None:
        paced = not self._pipeline.source.is_live
        wall_start = time.monotonic()
        stream_start: float | None = None
        last_frame = time.monotonic()
        try:
            while not self._stop.is_set():
                with self._lock:
                    pending, self._pending_filter = self._pending_filter, None
                    restart, self._pending_restart = self._pending_restart, None
                if restart is not None:
                    self._pipeline.restart(restart[0])
                    # A restart drops the stale result: the session must not
                    # take a pose from before the recording began.
                    with self._lock:
                        self._latest = None
                        self._restarts += 1
                if pending is not None:
                    self._pipeline.set_filter(pending)
                result = self._pipeline.step()
                if result is None:
                    break
                if paced:
                    if stream_start is None:
                        stream_start = result.raw.timestamp
                    due = wall_start + (result.raw.timestamp - stream_start)
                    self._stop.wait(max(0.0, due - time.monotonic()))
                now = time.monotonic()
                self._publish(result, now - last_frame)
                last_frame = now
        except Exception as exc:  # surfaced to the UI instead of dying silently
            log.exception("perception failed")
            with self._lock:
                self._error = str(exc)
        with self._lock:
            self._finished = True
        log.info("perception stopped", extra=fields(frames=self._frames))

    def _publish(self, result: PerceptionResult, interval: float) -> None:
        def smooth(old: float, new: float) -> float:
            return new if self._frames == 0 else old + _STATS_SMOOTHING * (new - old)

        with self._lock:
            self._latest = result
            if interval > 0.0:
                self._rate = smooth(self._rate, 1.0 / interval)
            self._processing = smooth(self._processing, result.processing_time)
            self._latency = smooth(self._latency, result.latency)
            self._detection = smooth(self._detection, 1.0 if result.raw.detected else 0.0)
            self._frames += 1
