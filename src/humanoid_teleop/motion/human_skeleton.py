"""The normalized human skeleton: body-relative, metric, robot-independent.

Body frame: origin at the hip midpoint; x forward (out of the chest), y to the
person's left (right hip -> left hip), z up (hips -> shoulders), right-handed.
Positions are metres in that frame, so they don't change when the person
turns, steps sideways or moves closer to the camera; those changes show up in
the separate camera-relative fields.

Angles are radians. NaN means "not observable": a landmark the angle needs
was below the confidence threshold.

Two torso modes:

* ``full``: hips and shoulders visible; the frame comes from both.
* ``upper``: hips out of view (sitting at a desk, close to a webcam). The
  frame comes from the shoulder line and the camera's vertical, and the hip
  midpoint is estimated below the shoulders. Torso pitch is then not
  observable (NaN), and roll is the tilt of the shoulder line.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Literal

import numpy as np

from humanoid_teleop.common.math import FloatArray
from humanoid_teleop.perception.pose_types import Landmark

TorsoMode = Literal["full", "upper"]


@dataclass(frozen=True)
class JointAngles:
    torso_pitch: float  # torso leaning forward, from vertical
    torso_roll: float  # torso leaning to the person's left, from vertical
    body_yaw: float  # turned to the person's left, relative to facing the camera
    head_yaw: float  # looking left, relative to the torso
    head_pitch: float  # looking up, relative to the torso (ear -> nose line)
    left_shoulder_elevation: float  # upper arm from hanging: 0 down, 90 level, 180 up
    right_shoulder_elevation: float
    left_shoulder_plane: float  # direction of the raise: 0 forward, 90 sideways out
    right_shoulder_plane: float  # (NaN while the arm hangs, where it's undefined)
    left_elbow_flexion: float  # 0 = straight arm
    right_elbow_flexion: float
    left_hip_flexion: float  # thigh forward (0 = standing)
    right_hip_flexion: float
    left_hip_abduction: float
    right_hip_abduction: float
    left_knee_flexion: float  # 0 = straight leg
    right_knee_flexion: float

    def as_dict(self) -> dict[str, float]:
        return {f.name: getattr(self, f.name) for f in fields(self)}


@dataclass(frozen=True)
class LimbDirections:
    """Unit vectors in the body frame (NaN when not observable)."""

    left_upper_arm: FloatArray
    right_upper_arm: FloatArray
    left_forearm: FloatArray
    right_forearm: FloatArray
    left_thigh: FloatArray
    right_thigh: FloatArray
    left_shin: FloatArray
    right_shin: FloatArray


@dataclass(frozen=True)
class HumanSkeleton:
    timestamp: float
    positions: FloatArray  # (NUM_LANDMARKS, 3) body frame, metres
    confidence: FloatArray  # (NUM_LANDMARKS,)
    body_to_camera: FloatArray  # (3, 3): columns are the body axes in camera axes
    shoulder_width: float  # m: the person's own proportions, for retargeting
    torso_length: float  # m, hip midpoint to shoulder midpoint
    image_size: tuple[int, int]  # (width, height) of the source image, pixels
    root_image: FloatArray  # (2,) hip midpoint in normalized image coordinates
    torso_image_length: float  # torso length in normalized image units (distance proxy)
    angles: JointAngles
    limbs: LimbDirections
    velocities: FloatArray | None  # (NUM_LANDMARKS, 3) m/s in the body frame
    root_image_velocity: FloatArray | None  # (2,) normalized image units / s
    stale: bool  # built from a pose the filter is holding through a dropout
    torso_mode: TorsoMode

    def position(self, landmark: Landmark) -> FloatArray:
        return np.asarray(self.positions[landmark])
