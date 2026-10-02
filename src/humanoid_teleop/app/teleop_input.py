"""Where the session gets operator poses from.

* ``ThreadedTeleopInput``: a ``PerceptionRunner`` on its own thread (live
  cameras, the interactive sandbox). Whatever pose is newest when the
  simulation asks is used, as it would be on a real robot.
* ``SimClockTeleopInput``: steps a ``PerceptionPipeline`` in lockstep with
  simulation time. Pose timestamps are matched to simulated seconds, so a
  recorded or synthetic source gives the same robot motion on every run,
  regardless of CPU speed. Tests and headless runs use this.
"""

from __future__ import annotations

from typing import Protocol

from humanoid_teleop.app.perception_pipeline import PerceptionPipeline, PerceptionResult
from humanoid_teleop.app.perception_runner import PerceptionRunner


class TeleopInput(Protocol):
    @property
    def description(self) -> str: ...

    def poll(self, sim_time: float) -> PerceptionResult | None:
        """A pose newer than the last one returned, or None."""
        ...

    def latest(self) -> PerceptionResult | None:
        """The most recent pose (for display), new or not."""
        ...

    def close(self) -> None: ...


class ThreadedTeleopInput:
    def __init__(self, runner: PerceptionRunner, description: str) -> None:
        self._runner = runner
        self._description = description
        self._last_seen: float | None = None

    @property
    def description(self) -> str:
        return self._description

    @property
    def runner(self) -> PerceptionRunner:
        return self._runner

    def poll(self, sim_time: float) -> PerceptionResult | None:
        result = self._runner.latest()
        if result is None or result.raw.timestamp == self._last_seen:
            return None
        self._last_seen = result.raw.timestamp
        return result

    def latest(self) -> PerceptionResult | None:
        return self._runner.latest()

    def close(self) -> None:
        self._runner.stop()


class SimClockTeleopInput:
    """Source time t is consumed when simulated time reaches start + t."""

    def __init__(self, pipeline: PerceptionPipeline, start_time: float = 0.0) -> None:
        self._pipeline = pipeline
        self._start = start_time
        self._pending: PerceptionResult | None = None
        self._latest: PerceptionResult | None = None
        self._finished = False

    @property
    def description(self) -> str:
        return self._pipeline.source.description

    def restart_clock(self, sim_time: float) -> None:
        """Continue the source from where it is, aligned to ``sim_time`` (after a reset)."""
        position = self._latest.raw.timestamp if self._latest is not None else 0.0
        self._start = sim_time - position

    def poll(self, sim_time: float) -> PerceptionResult | None:
        newest: PerceptionResult | None = None
        while not self._finished:
            if self._pending is None:
                self._pending = self._pipeline.step()
                if self._pending is None:
                    self._finished = True
                    break
            if self._start + self._pending.raw.timestamp > sim_time + 1e-9:
                break
            newest, self._pending = self._pending, None
        if newest is not None:
            self._latest = newest
        return newest

    def latest(self) -> PerceptionResult | None:
        return self._latest

    def close(self) -> None:
        self._pipeline.close()
