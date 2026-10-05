from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from humanoid_teleop.perception.pose_types import NUM_LANDMARKS
from humanoid_teleop.recording import format as fmt
from humanoid_teleop.recording.format import Event, RecordingError
from humanoid_teleop.recording.replay import compare


def _frames(n: int = 3) -> fmt.Frames:
    rng = np.random.default_rng(0)
    points = rng.normal(size=(n, NUM_LANDMARKS, 2))
    points[1] = np.nan  # a frame without a detection
    return fmt.Frames(
        timestamp=np.arange(n) / 30.0,
        capture_time=100.0 + np.arange(n) / 30.0,
        detected=np.array([True, False, True][:n]),
        image_size=np.tile([640, 480], (n, 1)),
        image_points=points,
        world_points=rng.normal(size=(n, NUM_LANDMARKS, 3)),
        confidence=rng.uniform(size=(n, NUM_LANDMARKS)),
        filter_kind=np.array(["one_euro", "one_euro", "none"][:n]),
    )


def _telemetry(m: int = 4) -> fmt.Telemetry:
    rng = np.random.default_rng(1)
    return fmt.Telemetry(
        step=np.arange(m) * 10,
        time=np.arange(m, dtype=np.float64) * 0.02,
        qpos=rng.normal(size=(m, 36)),
        qvel=rng.normal(size=(m, 35)),
        torque=rng.normal(size=(m, 29)),
        estimate_position=rng.normal(size=(m, 3)),
        estimate_orientation=rng.normal(size=(m, 4)),
    )


EVENTS = [
    Event(0, "mode", {"value": "balance"}),
    Event(5, "pose", {"timestamp": 0.0}),
    Event(12, "drive", {"command": [0.1, 0.0, 0.2, "WALK"]}),
    Event(30, "reset", {}),
]


def _write(tmp_path: Path, **overrides: object) -> Path:
    directory = tmp_path / "rec"
    meta = {"steps": 40, "config": {}, "model_sha256": "x", "teleop_source": None}
    fmt.write(
        directory,
        {**meta, **overrides},
        _frames(),
        EVENTS,
        _telemetry(),
    )
    return directory


def test_round_trip_is_exact(tmp_path: Path) -> None:
    recording = fmt.read(_write(tmp_path))
    frames = _frames()
    for name in fmt.Frames.__dataclass_fields__:
        np.testing.assert_array_equal(getattr(recording.frames, name), getattr(frames, name))
    assert list(recording.events) == EVENTS
    np.testing.assert_array_equal(recording.telemetry.qpos, _telemetry().qpos)
    assert recording.steps == 40


def _corrupt_events(directory: Path, lines: list[str]) -> None:
    (directory / fmt.EVENTS).write_text("\n".join(lines) + "\n")


@pytest.mark.parametrize(
    ("lines", "message"),
    [
        (['{"step": 1, "kind": "teleport", "value": 1}'], "unknown event kind"),
        (['{"step": 1, "kind": "push", "direction": "left"}'], "needs exactly"),
        (['{"step": 3, "kind": "reset"}', '{"step": 2, "kind": "reset"}'], "out of order"),
        (['{"step": -1, "kind": "reset"}'], "non-negative"),
        (["{not json"], "invalid JSON"),
        (['{"step": 99, "kind": "reset"}'], "beyond the recording"),
    ],
)
def test_malformed_events_are_rejected(tmp_path: Path, lines: list[str], message: str) -> None:
    directory = _write(tmp_path)
    _corrupt_events(directory, lines)
    with pytest.raises(RecordingError, match=message):
        fmt.read(directory)


def test_wrong_version_and_missing_files_are_rejected(tmp_path: Path) -> None:
    directory = _write(tmp_path)
    meta = json.loads((directory / fmt.META).read_text())
    (directory / fmt.META).write_text(json.dumps({**meta, "version": 99}))
    with pytest.raises(RecordingError, match="version 99"):
        fmt.read(directory)
    (directory / fmt.TELEMETRY).unlink()
    with pytest.raises(RecordingError, match=r"missing telemetry\.npz"):
        fmt.read(directory)


def test_bad_frame_arrays_are_rejected(tmp_path: Path) -> None:
    directory = _write(tmp_path)
    arrays = vars(_frames())
    np.savez(directory / fmt.FRAMES, **{**arrays, "timestamp": np.array([0.2, 0.1, 0.3])})
    with pytest.raises(RecordingError, match="non-decreasing"):
        fmt.read(directory)
    np.savez(directory / fmt.FRAMES, **{**arrays, "confidence": np.zeros((3, 5))})
    with pytest.raises(RecordingError, match="confidence has shape"):
        fmt.read(directory)
    # Object arrays would need pickle to load: refused, never executed.
    np.savez(directory / fmt.FRAMES, **{**arrays, "detected": np.array([{}, {}, {}], dtype=object)})
    with pytest.raises(RecordingError, match="unreadable"):
        fmt.read(directory)


def test_compare_finds_the_first_divergence() -> None:
    recorded = _telemetry()
    assert compare(recorded, recorded).exact
    qpos = recorded.qpos.copy()
    qpos[2, 5] += 1e-12
    replayed = fmt.Telemetry(**{**vars(recorded), "qpos": qpos})
    result = compare(recorded, replayed)
    assert not result.exact
    assert result.first_divergence_step == 20
    assert result.max_position_error == pytest.approx(1e-12, rel=0.01)
    shifted = fmt.Telemetry(**{**vars(recorded), "step": recorded.step + 1})
    with pytest.raises(RecordingError, match="different steps"):
        compare(recorded, shifted)
