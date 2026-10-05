"""The recording format (version 1): a directory of four files.

    meta.json       format, version, commit, robot model hash, session setup, config
    frames.npz      every raw operator pose (landmarks, no images) and the filter it met
    events.jsonl    what changed the session, one JSON object per line, by step
    telemetry.npz   robot state at recording.telemetry_rate_hz, to check a replay

Steps count physics steps from the start of the recording. Arrays are float64
so a replay reproduces the recorded inputs exactly. Nothing is pickled: a
recording is data, and loading one validates it and fails with a
``RecordingError`` naming the problem. See docs/adr/0001-recording-format.md.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from humanoid_teleop.common.errors import HumanoidTeleopError
from humanoid_teleop.common.math import FloatArray
from humanoid_teleop.perception.pose_types import NUM_LANDMARKS

FORMAT = "humanoid-teleop-recording"
VERSION = 1
META, FRAMES, EVENTS, TELEMETRY = "meta.json", "frames.npz", "events.jsonl", "telemetry.npz"

# Event kinds and their payload keys. "pose": the session took the operator
# pose with this source timestamp; the rest are the session calls of the same name.
EVENT_FIELDS: dict[str, tuple[str, ...]] = {
    "pose": ("timestamp",),
    "mode": ("value",),
    "teleop_enabled": ("value",),
    "state_source": ("value",),
    "noise_scale": ("value",),
    "drive": ("command",),  # [forward, lateral, yaw rate, gait] or null
    "push": ("direction", "force"),
    "reset": (),
}


class RecordingError(HumanoidTeleopError):
    """A recording is missing, malformed, or doesn't fit this software."""


@dataclass(frozen=True)
class Frames:
    """Raw operator poses, in the order the perception pipeline received them."""

    timestamp: FloatArray  # (N,) s, source time, non-decreasing
    capture_time: FloatArray  # (N,) monotonic clock at capture (latency display only)
    detected: np.ndarray  # (N,) bool
    image_size: np.ndarray  # (N, 2) int: width, height
    image_points: FloatArray  # (N, NUM_LANDMARKS, 2)
    world_points: FloatArray  # (N, NUM_LANDMARKS, 3)
    confidence: FloatArray  # (N, NUM_LANDMARKS)
    filter_kind: np.ndarray  # (N,) str: the temporal filter this frame went through

    def __len__(self) -> int:
        return len(self.timestamp)


@dataclass(frozen=True)
class Event:
    step: int
    kind: str
    payload: dict[str, Any]


@dataclass(frozen=True)
class Telemetry:
    step: np.ndarray  # (M,) int
    time: FloatArray  # (M,) s, simulation time (restarts at a reset)
    qpos: FloatArray  # (M, nq) MuJoCo generalized positions
    qvel: FloatArray  # (M, nv)
    torque: FloatArray  # (M, nu) commanded joint torques
    estimate_position: FloatArray  # (M, 3) estimated base position
    estimate_orientation: FloatArray  # (M, 4) estimated base orientation (w, x, y, z)


@dataclass(frozen=True)
class Recording:
    directory: Path
    meta: dict[str, Any]
    frames: Frames
    events: tuple[Event, ...]
    telemetry: Telemetry

    @property
    def steps(self) -> int:
        return int(self.meta["steps"])


def write(
    directory: Path,
    meta: dict[str, Any],
    frames: Frames,
    events: list[Event],
    telemetry: Telemetry,
) -> None:
    directory.mkdir(parents=True, exist_ok=False)
    (directory / META).write_text(
        json.dumps({**meta, "format": FORMAT, "version": VERSION}, indent=2)
    )
    np.savez_compressed(directory / FRAMES, **_arrays(frames))
    with (directory / EVENTS).open("w") as handle:
        for event in events:
            handle.write(
                json.dumps({"step": event.step, "kind": event.kind, **event.payload}) + "\n"
            )
    np.savez_compressed(directory / TELEMETRY, **_arrays(telemetry))


def read(directory: Path) -> Recording:
    """Load and validate a recording; raises ``RecordingError``."""
    for name in (META, FRAMES, EVENTS, TELEMETRY):
        if not (directory / name).is_file():
            raise RecordingError(f"{directory}: missing {name}")
    try:
        meta = json.loads((directory / META).read_text())
    except json.JSONDecodeError as exc:
        raise RecordingError(f"{directory / META}: invalid JSON: {exc}") from exc
    if not isinstance(meta, dict) or meta.get("format") != FORMAT:
        raise RecordingError(f"{directory}: not a {FORMAT}")
    if meta.get("version") != VERSION:
        raise RecordingError(
            f"{directory}: format version {meta.get('version')}, expected {VERSION}"
        )
    frames = _read_frames(directory / FRAMES)
    events = _read_events(directory / EVENTS)
    telemetry = _read_telemetry(directory / TELEMETRY)
    steps = meta.get("steps")
    if not isinstance(steps, int) or steps < 0:
        raise RecordingError(f"{directory / META}: 'steps' must be a non-negative integer")
    if events and events[-1].step > steps:
        raise RecordingError(f"{directory / EVENTS}: an event lies beyond the recording's end")
    return Recording(directory, meta, frames, tuple(events), telemetry)


def _arrays(record: Frames | Telemetry) -> dict[str, Any]:
    # dict[str, Any]: numpy's stub reads **kwargs of arrays as its allow_pickle flag.
    return {name: np.asarray(value) for name, value in vars(record).items()}


def _load(path: Path, names: tuple[str, ...]) -> dict[str, np.ndarray]:
    try:
        with np.load(path, allow_pickle=False) as data:
            missing = set(names) - set(data.files)
            if missing:
                raise RecordingError(f"{path}: missing arrays {sorted(missing)}")
            return {name: data[name] for name in names}
    except (OSError, ValueError) as exc:
        raise RecordingError(f"{path}: unreadable: {exc}") from exc


def _read_frames(path: Path) -> Frames:
    fields = tuple(Frames.__dataclass_fields__)
    a = _load(path, fields)
    n = len(a["timestamp"])
    shapes = {
        "timestamp": (n,),
        "capture_time": (n,),
        "detected": (n,),
        "image_size": (n, 2),
        "image_points": (n, NUM_LANDMARKS, 2),
        "world_points": (n, NUM_LANDMARKS, 3),
        "confidence": (n, NUM_LANDMARKS),
        "filter_kind": (n,),
    }
    for name, shape in shapes.items():
        if a[name].shape != shape:
            raise RecordingError(f"{path}: {name} has shape {a[name].shape}, expected {shape}")
    if not np.all(np.isfinite(a["timestamp"])) or np.any(np.diff(a["timestamp"]) < 0.0):
        raise RecordingError(f"{path}: timestamps must be finite and non-decreasing")
    return Frames(**a)


def _read_events(path: Path) -> list[Event]:
    events: list[Event] = []
    for number, line in enumerate(path.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        where = f"{path}:{number}"
        try:
            raw = json.loads(line)
        except json.JSONDecodeError as exc:
            raise RecordingError(f"{where}: invalid JSON: {exc}") from exc
        if not isinstance(raw, dict):
            raise RecordingError(f"{where}: expected an object")
        step, kind = raw.pop("step", None), raw.pop("kind", None)
        if not isinstance(step, int) or step < 0:
            raise RecordingError(f"{where}: 'step' must be a non-negative integer")
        if kind not in EVENT_FIELDS:
            raise RecordingError(f"{where}: unknown event kind {kind!r}")
        if set(raw) != set(EVENT_FIELDS[kind]):
            raise RecordingError(f"{where}: {kind} needs exactly {list(EVENT_FIELDS[kind])}")
        if events and step < events[-1].step:
            raise RecordingError(f"{where}: events out of order")
        events.append(Event(step, kind, raw))
    return events


def _read_telemetry(path: Path) -> Telemetry:
    fields = tuple(Telemetry.__dataclass_fields__)
    a = _load(path, fields)
    m = len(a["step"])
    for name in fields:
        if a[name].shape[:1] != (m,):
            raise RecordingError(f"{path}: {name} has {a[name].shape[:1]} rows, expected {m}")
    if np.any(np.diff(a["step"]) <= 0):
        raise RecordingError(f"{path}: telemetry steps must increase")
    return Telemetry(**a)
