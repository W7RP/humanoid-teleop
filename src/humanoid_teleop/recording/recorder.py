"""Collects a session as it runs; ``save`` writes it in the recording format."""

from __future__ import annotations

import hashlib
import subprocess
import threading
from pathlib import Path
from typing import Any

import numpy as np

from humanoid_teleop.common.config import FilterKind
from humanoid_teleop.common.math import FloatArray
from humanoid_teleop.perception.pose_types import NUM_LANDMARKS, PoseFrame
from humanoid_teleop.recording import format as fmt


class SessionRecorder:
    """Frames may arrive on the perception thread; everything else on the session's."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._frames: list[tuple[PoseFrame, FilterKind]] = []
        self._events: list[fmt.Event] = []
        self._telemetry: dict[str, list[FloatArray]] = {
            name: [] for name in fmt.Telemetry.__dataclass_fields__
        }
        self._closed = False

    @property
    def frame_count(self) -> int:
        with self._lock:
            return len(self._frames)

    def frame(self, pose: PoseFrame, filter_kind: FilterKind) -> None:
        with self._lock:
            if not self._closed:
                self._frames.append((pose, filter_kind))

    def event(self, step: int, kind: str, **payload: Any) -> None:
        if set(payload) != set(fmt.EVENT_FIELDS[kind]):
            raise ValueError(f"{kind} events take {fmt.EVENT_FIELDS[kind]}, got {sorted(payload)}")
        self._events.append(fmt.Event(step, kind, payload))

    def sample(self, step: int, **values: FloatArray | float) -> None:
        for name, value in {"step": step, **values}.items():
            self._telemetry[name].append(
                np.array(value, dtype=np.float64 if name != "step" else np.int64)
            )

    def close(self) -> None:
        """Stop taking frames (a perception thread may still be delivering them)."""
        with self._lock:
            self._closed = True

    def save(self, directory: Path, meta: dict[str, Any]) -> Path:
        self.close()
        fmt.write(directory, meta, self._frame_arrays(), self._events, self._telemetry_arrays())
        return directory

    def _frame_arrays(self) -> fmt.Frames:
        with self._lock:
            frames = list(self._frames)
        if not frames:
            empty = np.zeros((0, NUM_LANDMARKS))
            return fmt.Frames(
                timestamp=np.zeros(0),
                capture_time=np.zeros(0),
                detected=np.zeros(0, dtype=bool),
                image_size=np.zeros((0, 2), dtype=np.int64),
                image_points=np.zeros((0, NUM_LANDMARKS, 2)),
                world_points=np.zeros((0, NUM_LANDMARKS, 3)),
                confidence=empty,
                filter_kind=np.zeros(0, dtype="<U16"),
            )
        poses = [pose for pose, _ in frames]
        return fmt.Frames(
            timestamp=np.array([p.timestamp for p in poses], dtype=np.float64),
            capture_time=np.array([p.capture_time for p in poses], dtype=np.float64),
            detected=np.array([p.detected for p in poses], dtype=bool),
            image_size=np.array([p.image_size for p in poses], dtype=np.int64),
            image_points=np.stack([p.image_points for p in poses]).astype(np.float64),
            world_points=np.stack([p.world_points for p in poses]).astype(np.float64),
            confidence=np.stack([p.confidence for p in poses]).astype(np.float64),
            filter_kind=np.array([kind for _, kind in frames], dtype="<U16"),
        )

    def telemetry(self) -> fmt.Telemetry:
        """The robot-state samples so far."""
        return self._telemetry_arrays()

    def _telemetry_arrays(self) -> fmt.Telemetry:
        arrays = {name: np.array(values) for name, values in self._telemetry.items()}
        if not self._telemetry["step"]:
            arrays = {name: np.zeros((0,)) for name in arrays}
        return fmt.Telemetry(**arrays)


def tree_sha256(directory: Path) -> str:
    """One hash over every file under ``directory`` (names and contents, sorted)."""
    digest = hashlib.sha256()
    for path in sorted(p for p in directory.rglob("*") if p.is_file()):
        digest.update(path.relative_to(directory).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def git_commit(directory: Path) -> str:
    """The checked-out commit (with '+dirty' for local changes), or 'unknown'."""
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=directory, capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=directory,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return commit + ("+dirty" if dirty else "")
