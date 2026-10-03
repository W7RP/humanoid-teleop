"""Synthetic poses: a stick-figure human with known joint angles.

The figure has adult proportions and is posed by named angles
(``SyntheticBodyPose``), then seen by a virtual pinhole camera it faces. It
produces ``PoseFrame``s exactly like a real estimator, but with ground truth,
optional noise and no camera or model, which makes it the reference for tests
and for tuning filters.

Body frame (used to build the figure): x forward, y to the person's left, z
up, origin at the hip midpoint. Angle conventions match the skeleton analysis
in ``motion/normalization.py`` for single-plane motions.
"""

from __future__ import annotations

import dataclasses
import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from humanoid_teleop.common.config import SyntheticConfig
from humanoid_teleop.common.errors import SourceError
from humanoid_teleop.common.math import FloatArray
from humanoid_teleop.perception.pose_source import PoseSample
from humanoid_teleop.perception.pose_types import (
    NUM_LANDMARKS,
    Landmark,
    PoseFrame,
    side_landmark,
)

L = Landmark

# Figure dimensions (m), roughly a 1.75 m adult.
HIP_HALF_WIDTH = 0.10
SHOULDER_HALF_WIDTH = 0.19
TORSO_LENGTH = 0.50  # hip midpoint to shoulder midpoint
NECK_LENGTH = 0.12
UPPER_ARM = 0.30
FOREARM = 0.26
HAND = 0.08
THIGH = 0.42
SHIN = 0.42


@dataclass(frozen=True)
class SyntheticBodyPose:
    """Joint angles (rad) driving the figure; zero is standing, arms hanging."""

    torso_pitch: float = 0.0  # lean forward
    torso_roll: float = 0.0  # lean to the person's left
    body_yaw: float = 0.0  # turn to the person's left, relative to facing the camera
    head_yaw: float = 0.0  # look left
    head_pitch: float = 0.0  # look up
    left_shoulder_flexion: float = 0.0  # raise forward
    right_shoulder_flexion: float = 0.0
    left_shoulder_abduction: float = 0.0  # raise sideways (outward)
    right_shoulder_abduction: float = 0.0
    left_elbow_flexion: float = 0.0
    right_elbow_flexion: float = 0.0
    left_hip_flexion: float = 0.0  # thigh forward
    right_hip_flexion: float = 0.0
    left_hip_abduction: float = 0.0
    right_hip_abduction: float = 0.0
    left_knee_flexion: float = 0.0
    right_knee_flexion: float = 0.0
    # Hip midpoint offset in camera axes (m): x right, y down, z away.
    root_offset: tuple[float, float, float] = field(default=(0.0, 0.0, 0.0))


def _rot_x(a: float) -> FloatArray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _rot_y(a: float) -> FloatArray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def _rot_z(a: float) -> FloatArray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def _rotate_about(v: FloatArray, axis: FloatArray, angle: float) -> FloatArray:
    """Rodrigues rotation of ``v`` about unit ``axis``."""
    rotated = (
        v * math.cos(angle)
        + np.cross(axis, v) * math.sin(angle)
        + axis * np.dot(axis, v) * (1 - math.cos(angle))
    )
    return np.asarray(rotated, dtype=np.float64)


def _bend(direction: FloatArray, toward: FloatArray, angle: float) -> FloatArray:
    """Rotate ``direction`` by ``angle`` in the plane that turns it toward ``toward``."""
    axis = np.cross(direction, toward)
    if np.linalg.norm(axis) < 1e-9:
        axis = np.cross(direction, np.array([0.0, 0.0, 1.0]))
    return _rotate_about(direction, axis / np.linalg.norm(axis), angle)


def _limb_direction(flexion: float, abduction: float, outward: float) -> FloatArray:
    """Hanging (0, 0, -1) raised forward by ``flexion`` and outward by ``abduction``."""
    hanging = np.array([0.0, 0.0, -1.0])
    return np.asarray(_rot_x(outward * abduction) @ _rot_y(-flexion) @ hanging, dtype=np.float64)


def body_points(pose: SyntheticBodyPose) -> FloatArray:
    """Landmark positions in the body frame (NUM_LANDMARKS, 3)."""
    points = np.zeros((NUM_LANDMARKS, 3))
    forward = np.array([1.0, 0.0, 0.0])
    upper = _rot_y(pose.torso_pitch) @ _rot_x(-pose.torso_roll)  # upper-body lean

    for side, sign in (("LEFT", 1.0), ("RIGHT", -1.0)):
        hip = np.array([0.0, sign * HIP_HALF_WIDTH, 0.0])
        thigh = _limb_direction(
            getattr(pose, f"{side.lower()}_hip_flexion"),
            getattr(pose, f"{side.lower()}_hip_abduction"),
            sign,
        )
        knee = hip + THIGH * thigh
        shin = _bend(thigh, -forward, getattr(pose, f"{side.lower()}_knee_flexion"))
        ankle = knee + SHIN * shin
        points[side_landmark(side, "HIP")] = hip
        points[side_landmark(side, "KNEE")] = knee
        points[side_landmark(side, "ANKLE")] = ankle
        points[side_landmark(side, "HEEL")] = ankle + np.array([-0.05, 0.0, -0.06])
        points[side_landmark(side, "TOE")] = ankle + np.array([0.15, 0.0, -0.07])

        shoulder = upper @ np.array([0.0, sign * SHOULDER_HALF_WIDTH, TORSO_LENGTH])
        upper_arm = upper @ _limb_direction(
            getattr(pose, f"{side.lower()}_shoulder_flexion"),
            getattr(pose, f"{side.lower()}_shoulder_abduction"),
            sign,
        )
        elbow = shoulder + UPPER_ARM * upper_arm
        forearm = _bend(upper_arm, upper @ forward, getattr(pose, f"{side.lower()}_elbow_flexion"))
        wrist = elbow + FOREARM * forearm
        points[side_landmark(side, "SHOULDER")] = shoulder
        points[side_landmark(side, "ELBOW")] = elbow
        points[side_landmark(side, "WRIST")] = wrist
        points[side_landmark(side, "HAND")] = wrist + HAND * forearm

    neck = upper @ np.array([0.0, 0.0, TORSO_LENGTH + NECK_LENGTH])
    head = upper @ _rot_z(pose.head_yaw) @ _rot_y(-pose.head_pitch)
    for landmark, offset in (
        (L.NOSE, (0.10, 0.0, 0.0)),
        (L.LEFT_EYE, (0.08, 0.035, 0.03)),
        (L.RIGHT_EYE, (0.08, -0.035, 0.03)),
        (L.LEFT_EAR, (0.0, 0.075, 0.0)),
        (L.RIGHT_EAR, (0.0, -0.075, 0.0)),
    ):
        points[landmark] = neck + head @ np.array(offset)
    return np.asarray((_rot_z(pose.body_yaw) @ points.T).T)


# Body frame -> camera axes for a person facing the camera: their forward is
# toward the camera (-z), their left is the image's right (+x), up is -y.
BODY_TO_CAMERA = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, -1.0], [-1.0, 0.0, 0.0]])


def render_pose(
    pose: SyntheticBodyPose,
    config: SyntheticConfig,
    timestamp: float,
    rng: np.random.Generator | None = None,
) -> PoseFrame:
    """Project the figure through the virtual camera into a ``PoseFrame``."""
    world = (BODY_TO_CAMERA @ body_points(pose).T).T
    camera = world + np.array([0.0, 0.0, config.camera_distance]) + np.array(pose.root_offset)
    aspect = config.image_width / config.image_height
    image = np.stack(
        [
            0.5 + config.focal_length * camera[:, 0] / camera[:, 2],
            0.5 + config.focal_length * aspect * camera[:, 1] / camera[:, 2],
        ],
        axis=1,
    )
    if rng is not None:
        world = world + rng.normal(0.0, config.world_noise, world.shape)
        image = image + rng.normal(0.0, config.image_noise, image.shape)
    return PoseFrame(
        timestamp=timestamp,
        capture_time=time.monotonic(),
        detected=True,
        image_size=(config.image_width, config.image_height),
        image_points=image,
        world_points=world,
        confidence=np.ones(NUM_LANDMARKS),
    )


Motion = Callable[[float], SyntheticBodyPose]


def _wave(t: float) -> SyntheticBodyPose:
    return SyntheticBodyPose(
        right_shoulder_abduction=math.radians(150),
        right_elbow_flexion=math.radians(45 + 30 * math.sin(2 * math.pi * 1.2 * t)),
    )


def _arms(t: float) -> SyntheticBodyPose:
    phase = 0.5 - 0.5 * math.cos(2 * math.pi * 0.25 * t)  # 0 -> 1 -> 0 over 4 s
    return SyntheticBodyPose(
        left_shoulder_flexion=math.radians(90) * phase,
        right_shoulder_abduction=math.radians(90) * phase,
        right_elbow_flexion=math.radians(20),
    )


def _walk(t: float) -> SyntheticBodyPose:
    """Walking in place at 1.8 steps/s: alternating knee lifts, opposite arm swing."""
    omega = 2 * math.pi * 0.9  # one stride = two steps
    left = max(0.0, math.sin(omega * t))
    right = max(0.0, -math.sin(omega * t))
    swing = math.radians(25) * math.sin(omega * t)
    return SyntheticBodyPose(
        left_hip_flexion=math.radians(50) * left,
        left_knee_flexion=math.radians(90) * left,
        right_hip_flexion=math.radians(50) * right,
        right_knee_flexion=math.radians(90) * right,
        left_shoulder_flexion=-swing,
        right_shoulder_flexion=swing,
        left_elbow_flexion=math.radians(30),
        right_elbow_flexion=math.radians(30),
        root_offset=(0.0, -0.03 * max(left, right), 0.0),
    )


def _look(t: float) -> SyntheticBodyPose:
    return SyntheticBodyPose(
        head_yaw=math.radians(45) * math.sin(2 * math.pi * 0.2 * t),
        head_pitch=math.radians(15) * math.sin(2 * math.pi * 0.1 * t),
    )


def _lean(t: float) -> SyntheticBodyPose:
    return SyntheticBodyPose(torso_roll=math.radians(15) * math.sin(2 * math.pi * 0.2 * t))


def _squat(t: float) -> SyntheticBodyPose:
    depth = 0.5 - 0.5 * math.cos(2 * math.pi * 0.25 * t)
    return SyntheticBodyPose(
        left_hip_flexion=math.radians(80) * depth,
        right_hip_flexion=math.radians(80) * depth,
        left_knee_flexion=math.radians(110) * depth,
        right_knee_flexion=math.radians(110) * depth,
        torso_pitch=math.radians(25) * depth,
        left_shoulder_flexion=math.radians(80) * depth,
        right_shoulder_flexion=math.radians(80) * depth,
        root_offset=(0.0, 0.35 * depth, 0.0),
    )


def _idle(t: float) -> SyntheticBodyPose:
    return SyntheticBodyPose(torso_roll=math.radians(1.5) * math.sin(2 * math.pi * 0.3 * t))


def _run(t: float) -> SyntheticBodyPose:
    """Running in place at 3 steps/s: high knees, bent arms, more bounce."""
    omega = 2 * math.pi * 1.5
    left = max(0.0, math.sin(omega * t))
    right = max(0.0, -math.sin(omega * t))
    swing = math.radians(40) * math.sin(omega * t)
    return SyntheticBodyPose(
        torso_pitch=math.radians(8),
        left_hip_flexion=math.radians(70) * left,
        left_knee_flexion=math.radians(110) * left,
        right_hip_flexion=math.radians(70) * right,
        right_knee_flexion=math.radians(110) * right,
        left_shoulder_flexion=-swing,
        right_shoulder_flexion=swing,
        left_elbow_flexion=math.radians(90),
        right_elbow_flexion=math.radians(90),
        root_offset=(0.0, -0.06 * max(left, right), 0.0),
    )


def _point(t: float) -> SyntheticBodyPose:
    """Right arm held straight out in front at shoulder height, tiny sway."""
    return SyntheticBodyPose(
        right_shoulder_flexion=math.radians(85 + 2 * math.sin(2 * math.pi * 0.5 * t)),
    )


def _reach(t: float) -> SyntheticBodyPose:
    """Left hand reaching forward with a bent elbow, slowly in and out."""
    return SyntheticBodyPose(
        left_shoulder_flexion=math.radians(58 + 7 * math.sin(2 * math.pi * 0.4 * t)),
        left_elbow_flexion=math.radians(45),
    )


def _crouch(t: float) -> SyntheticBodyPose:
    del t
    return SyntheticBodyPose(
        torso_pitch=math.radians(15),
        left_hip_flexion=math.radians(60),
        right_hip_flexion=math.radians(60),
        left_knee_flexion=math.radians(100),
        right_knee_flexion=math.radians(100),
        root_offset=(0.0, 0.25, 0.0),
    )


def _turn(t: float) -> SyntheticBodyPose:
    """Shoulders turned 35 degrees to the left, then to the right (6 s cycle)."""
    side = 1.0 if (t % 6.0) < 3.0 else -1.0
    return SyntheticBodyPose(body_yaw=side * math.radians(35))


def _strafe(t: float) -> SyntheticBodyPose:
    """Standing 0.5 m to the left of the start spot, then to the right (6 s cycle)."""
    side = 1.0 if (t % 6.0) < 3.0 else -1.0
    # The person's left is the image's right (+x) for someone facing the camera.
    return SyntheticBodyPose(root_offset=(side * 0.5, 0.0, 0.0))


def _stop(t: float) -> SyntheticBodyPose:
    """Both arms raised straight overhead."""
    del t
    return SyntheticBodyPose(
        left_shoulder_flexion=math.radians(170), right_shoulder_flexion=math.radians(170)
    )


MOTIONS: dict[str, Motion] = {
    "idle": _idle,
    "wave": _wave,
    "arms": _arms,
    "walk": _walk,
    "run": _run,
    "look": _look,
    "lean": _lean,
    "squat": _squat,
    "point": _point,
    "reach": _reach,
    "crouch": _crouch,
    "turn": _turn,
    "strafe": _strafe,
    "stop": _stop,
}
DEMO_SEGMENT = 5.0  # s per motion in the "demo" cycle
DEMO_MOTIONS = ("wave", "arms", "walk", "look", "lean", "squat", "point", "reach", "run")


def _demo(t: float) -> SyntheticBodyPose:
    name = DEMO_MOTIONS[int(t // DEMO_SEGMENT) % len(DEMO_MOTIONS)]
    return MOTIONS[name](t % DEMO_SEGMENT)


MOTIONS["demo"] = _demo


def blend(a: SyntheticBodyPose, b: SyntheticBodyPose, weight: float) -> SyntheticBodyPose:
    """Field-wise interpolation from ``a`` (weight 0) to ``b`` (weight 1)."""
    values: dict[str, Any] = {}
    for f in dataclasses.fields(SyntheticBodyPose):
        x, y = getattr(a, f.name), getattr(b, f.name)
        if isinstance(x, tuple):
            values[f.name] = tuple(p + weight * (q - p) for p, q in zip(x, y, strict=True))
        else:
            values[f.name] = x + weight * (y - x)
    return SyntheticBodyPose(**values)


class SyntheticPoseSource:
    """Generated poses at a fixed rate; deterministic for a given seed."""

    def __init__(
        self,
        motion: str,
        config: SyntheticConfig,
        duration: float | None = None,
        motion_function: Motion | None = None,
    ):
        """``motion`` names an entry of MOTIONS, or labels ``motion_function`` if given."""
        if motion_function is None and motion not in MOTIONS:
            raise SourceError(f"unknown synthetic motion {motion!r}; choose from {sorted(MOTIONS)}")
        self._name = motion
        self._motion = motion_function or MOTIONS[motion]
        self._config = config
        self._duration = duration
        self._rng = np.random.default_rng(config.seed)
        self._index = 0

    @property
    def description(self) -> str:
        return f"synthetic: {self._name}"

    @property
    def is_live(self) -> bool:
        return False

    @property
    def frame_rate(self) -> float | None:
        return self._config.frame_rate

    def truth(self, timestamp: float) -> SyntheticBodyPose:
        return self._motion(timestamp)

    def next(self) -> PoseSample | None:
        timestamp = self._index / self._config.frame_rate
        if self._duration is not None and timestamp > self._duration:
            return None
        self._index += 1
        noisy = self._config.world_noise > 0.0 or self._config.image_noise > 0.0
        pose = render_pose(
            self._motion(timestamp), self._config, timestamp, self._rng if noisy else None
        )
        return PoseSample(pose, frame=None)

    def close(self) -> None:
        pass
