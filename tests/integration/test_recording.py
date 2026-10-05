"""Recording a session and replaying it: the robot must move exactly as it did."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from humanoid_teleop.__main__ import main
from humanoid_teleop.app import perception_pipeline
from humanoid_teleop.app.perception_pipeline import PerceptionPipeline, open_pose_source
from humanoid_teleop.app.perception_runner import PerceptionRunner
from humanoid_teleop.app.replay_session import open_replay
from humanoid_teleop.app.session import PushDirection, SimulationSession
from humanoid_teleop.app.teleop_input import SimClockTeleopInput, ThreadedTeleopInput
from humanoid_teleop.common.config import AppConfig
from humanoid_teleop.common.types import GaitMode, LocomotionCommand
from humanoid_teleop.recording import format as fmt
from humanoid_teleop.recording.format import RecordingError
from humanoid_teleop.recording.recorder import SessionRecorder


def _scripted_recording(config: AppConfig, directory: Path) -> Path:
    """A headless session with an operator and one of every recorded call."""
    session = SimulationSession(config)
    pipeline = PerceptionPipeline(
        open_pose_source("synthetic:scenario", config), config, "one_euro"
    )
    session.attach_teleop(SimClockTeleopInput(pipeline))
    session.advance(300)  # history before the recording must not matter
    session.mode = "posture"
    session.start_recording(SessionRecorder())
    session.mode = "balance"
    session.advance(1000)
    session.drive(LocomotionCommand(0.15, 0.0, 0.0, GaitMode.WALK))
    session.advance(1001)
    session.push(PushDirection.LEFT, 30.0)
    session.sensor_noise_scale = 2.0
    session.state_source = "ground_truth"
    session.advance(499)
    session.drive(None)
    session.teleop_enabled = False
    session.advance(500)
    session.reset()
    session.teleop_enabled = True
    session.state_source = "estimated"
    session.advance(700)
    path = session.stop_recording(directory)
    session.close()
    return path


@pytest.fixture(scope="module")
def recording(config: AppConfig, tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _scripted_recording(config, tmp_path_factory.mktemp("rec") / "scripted")


def test_replay_reproduces_a_session_exactly(recording: Path) -> None:
    replay = open_replay(recording)
    replay.run_to_end()
    result = replay.comparison()
    replay.session.close()
    assert result.exact, result
    kinds = {event.kind for event in replay.recording.events}
    assert kinds == set(fmt.EVENT_FIELDS)  # every kind of call was exercised
    assert result.samples == len(replay.recording.telemetry.step) > 100


def test_replay_needs_neither_camera_nor_pose_model(
    recording: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_sources(*_: object) -> None:
        raise AssertionError("a replay must not open a pose source")

    monkeypatch.setattr(perception_pipeline, "open_pose_source", no_sources)
    monkeypatch.setattr(perception_pipeline, "MediaPipePoseEstimator", no_sources)
    replay = open_replay(recording)
    replay.run_to_end()
    status = replay.session.status()
    replay.session.close()
    assert status.teleop is not None and status.teleop.source.startswith("recording:")


def test_a_changed_recording_is_caught(recording: Path, tmp_path: Path) -> None:
    """Fault injection: a stronger push replays, but no longer matches."""
    tampered = tmp_path / "tampered"
    tampered.mkdir()
    for name in (fmt.META, fmt.FRAMES, fmt.TELEMETRY):
        (tampered / name).write_bytes((recording / name).read_bytes())
    lines = (recording / fmt.EVENTS).read_text().splitlines()
    lines = [line.replace('"force": 30.0', '"force": 45.0') for line in lines]
    (tampered / fmt.EVENTS).write_text("\n".join(lines) + "\n")
    push = next(e.step for e in fmt.read(recording).events if e.kind == "push")
    replay = open_replay(tampered)
    replay.run_to_end()
    result = replay.comparison()
    replay.session.close()
    assert not result.exact
    assert result.first_divergence_step is not None and result.first_divergence_step > push
    assert main(["replay", str(tampered), "--headless"]) == 1
    assert main(["replay", str(recording), "--headless"]) == 0


def test_a_different_robot_model_is_refused(recording: Path, tmp_path: Path) -> None:
    copy = tmp_path / "other_model"
    copy.mkdir()
    for name in (fmt.FRAMES, fmt.EVENTS, fmt.TELEMETRY):
        (copy / name).write_bytes((recording / name).read_bytes())
    meta = json.loads((recording / fmt.META).read_text())
    (copy / fmt.META).write_text(json.dumps({**meta, "model_sha256": "0" * 64}))
    with pytest.raises(RecordingError, match="different robot model"):
        open_replay(copy)
    open_replay(copy, allow_model_mismatch=True).session.close()


def test_recordings_are_small(recording: Path) -> None:
    seconds = fmt.read(recording).steps * 0.002
    size = sum(path.stat().st_size for path in recording.iterdir())
    assert size / seconds < 60_000  # bytes per second: about 3.6 MB per minute


def test_a_live_session_replays_exactly(config: AppConfig, tmp_path: Path) -> None:
    """Perception on its own thread, physics advanced by wall-clock ticks."""
    session = SimulationSession(config)
    pipeline = PerceptionPipeline(open_pose_source("synthetic:walk", config), config, "one_euro")
    runner = PerceptionRunner(pipeline)
    runner.start()
    session.attach_teleop(ThreadedTeleopInput(runner, pipeline.source.description))
    session.start()

    def run(seconds: float) -> None:
        last = time.perf_counter()
        end = last + seconds
        while time.perf_counter() < end:
            time.sleep(0.01)  # a UI frame, not synchronization
            now = time.perf_counter()
            session.tick(now - last)
            last = now

    run(0.3)
    session.start_recording(SessionRecorder())
    run(1.0)
    runner.set_filter("exponential")
    run(1.0)
    path = session.stop_recording(tmp_path / "live")
    session.close()
    replay = open_replay(path)
    assert len(replay.recording.frames) > 30
    replay.run_to_end()
    result = replay.comparison()
    replay.session.close()
    assert result.exact, result
