"""Display rows for the pose window. Pure text, testable without Qt."""

from __future__ import annotations

import math

from humanoid_teleop.app.perception_pipeline import PerceptionResult
from humanoid_teleop.app.perception_runner import RunnerStats
from humanoid_teleop.motion.human_skeleton import JointAngles

ANGLE_LABELS: tuple[tuple[str, str], ...] = (
    ("head_yaw", "Head yaw (left +)"),
    ("head_pitch", "Head pitch (up +)"),
    ("torso_pitch", "Torso lean fwd"),
    ("torso_roll", "Torso lean left"),
    ("body_yaw", "Body yaw (left +)"),
    ("left_shoulder_elevation", "L arm raised"),
    ("left_shoulder_plane", "L arm plane (side +)"),
    ("left_elbow_flexion", "L elbow"),
    ("right_shoulder_elevation", "R arm raised"),
    ("right_shoulder_plane", "R arm plane (side +)"),
    ("right_elbow_flexion", "R elbow"),
    ("left_hip_flexion", "L hip fwd"),
    ("left_knee_flexion", "L knee"),
    ("right_hip_flexion", "R hip fwd"),
    ("right_knee_flexion", "R knee"),
)


def degrees(value: float) -> str:
    return "—" if math.isnan(value) else f"{math.degrees(value):6.1f}°"


def angle_rows(angles: JointAngles | None) -> list[tuple[str, str]]:
    return [
        (label, "—" if angles is None else degrees(getattr(angles, key)))
        for key, label in ANGLE_LABELS
    ]


def stats_rows(
    description: str, filter_kind: str, stats: RunnerStats, result: PerceptionResult | None
) -> list[tuple[str, str]]:
    rows = [
        ("Source", description),
        ("Filter", filter_kind),
        ("Frames", str(stats.frames)),
        ("Frame rate", f"{stats.frame_rate:5.1f} fps"),
        ("Processing", f"{stats.processing_ms:5.1f} ms"),
        ("Latency", f"{stats.latency_ms:5.1f} ms"),
        ("Detection", f"{100 * stats.detection_rate:5.0f} %"),
    ]
    if result is not None:
        skeleton = result.skeleton
        rows += [
            ("Confidence", f"{result.raw.mean_confidence:4.2f}"),
            ("Torso", "—" if skeleton is None else skeleton.torso_mode),
            ("Held (dropout)", "yes" if result.filtered.stale else "no"),
        ]
        if skeleton is not None:
            rows.append(
                (
                    "Shoulders / torso",
                    f"{skeleton.shoulder_width:.2f} / {skeleton.torso_length:.2f} m",
                )
            )
    if stats.error:
        rows.append(("Error", stats.error))
    elif stats.finished:
        rows.append(("Status", "source finished"))
    return rows
