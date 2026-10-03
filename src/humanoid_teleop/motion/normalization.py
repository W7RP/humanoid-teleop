"""From a ``PoseFrame`` to a ``HumanSkeleton``.

Body frame from the torso (camera axes, from the metric landmarks):

    up      = normalize(shoulder_mid - hip_mid)
    left    = normalize(across - (across . up) up),  across = (Lhip - Rhip) + (Lsh - Rsh)
    forward = left x up

Torso lean and body yaw need the direction of gravity, which a single camera
doesn't measure. The camera is assumed upright, so up is -y in camera axes
(``CAMERA_UP``). A tilted camera shows up as a constant lean offset.

When the hips are not visible, the upper-body frame is used instead:

    left    = normalize(Lsh - Rsh)
    up      = normalize(CAMERA_UP - (CAMERA_UP . left) left)
    hip_mid = shoulder_mid - up * ratio * shoulder_width   (estimated)
"""

from __future__ import annotations

import math

import numpy as np

from humanoid_teleop.common.config import SkeletonConfig
from humanoid_teleop.common.math import FloatArray
from humanoid_teleop.motion.human_skeleton import (
    HumanSkeleton,
    JointAngles,
    LimbDirections,
    TorsoMode,
)
from humanoid_teleop.perception.pose_types import Landmark, PoseFrame, side_landmark

L = Landmark
CAMERA_UP = np.array([0.0, -1.0, 0.0])
CAMERA_RIGHT = np.array([1.0, 0.0, 0.0])
CAMERA_TOWARD_VIEWER = np.array([0.0, 0.0, -1.0])
_SHOULDERS = (L.LEFT_SHOULDER, L.RIGHT_SHOULDER)
_HIPS = (L.LEFT_HIP, L.RIGHT_HIP)
_NAN3 = np.full(3, np.nan)


def _unit(v: FloatArray) -> FloatArray:
    norm = float(np.linalg.norm(v))
    return v / norm if norm > 1e-9 else np.full_like(v, np.nan)


def _angle_between(a: FloatArray, b: FloatArray) -> float:
    if np.any(np.isnan(a)) or np.any(np.isnan(b)):
        return math.nan
    cosine = float(np.dot(_unit(a), _unit(b)))
    return math.acos(max(-1.0, min(1.0, cosine)))


class _Segments:
    """Body-frame segment vectors that are NaN unless both ends are trusted."""

    def __init__(self, positions: FloatArray, trusted: np.ndarray) -> None:
        self._p = positions
        self._trusted = trusted

    def vector(self, start: Landmark, end: Landmark) -> FloatArray:
        if not (self._trusted[start] and self._trusted[end]):
            return _NAN3.copy()
        return np.asarray(self._p[end] - self._p[start])

    def from_midpoint(self, a: Landmark, b: Landmark, end: Landmark) -> FloatArray:
        """Vector from the midpoint of ``a`` and ``b`` to ``end``."""
        if not (self._trusted[a] and self._trusted[b] and self._trusted[end]):
            return _NAN3.copy()
        return np.asarray(self._p[end] - (self._p[a] + self._p[b]) / 2.0)


def _raise_angles(v: FloatArray, outward: float) -> tuple[float, float]:
    """Flexion (forward) and abduction (outward) of a limb hanging along -z.

    Fine for legs, which stay below horizontal; for arms use ``_elevation``.
    """
    return math.atan2(v[0], -v[2]), math.atan2(outward * v[1], -v[2])


# Below this elevation the plane of a raise is too ill-conditioned to report.
MIN_ELEVATION_FOR_PLANE = math.radians(15.0)


def _elevation(v: FloatArray, outward: float) -> tuple[float, float]:
    """Elevation from hanging (0..pi) and plane of elevation (0 forward, pi/2 outward).

    Unlike flexion/abduction components, this stays meaningful above shoulder
    height: an arm raised 150 degrees sideways is elevation 150, plane 90.
    """
    elevation = _angle_between(v, np.array([0.0, 0.0, -1.0]))
    if math.isnan(elevation) or elevation < MIN_ELEVATION_FOR_PLANE:
        return elevation, math.nan
    return elevation, math.atan2(outward * v[1], v[0])


def _joint_angles(
    segments: _Segments, body_to_camera: FloatArray, torso_mode: TorsoMode
) -> tuple[JointAngles, LimbDirections]:
    up = body_to_camera[:, 2]
    forward = body_to_camera[:, 0]
    forward_flat = _unit(forward - np.dot(forward, CAMERA_UP) * CAMERA_UP)
    left_flat = np.cross(CAMERA_UP, forward_flat)
    vertical = float(np.dot(up, CAMERA_UP))

    head = segments.from_midpoint(L.LEFT_EAR, L.RIGHT_EAR, L.NOSE)
    limbs = {}
    values: dict[str, float] = {
        # In upper-body mode "up" is the camera vertical by construction.
        "torso_pitch": (
            math.atan2(float(np.dot(up, forward_flat)), vertical)
            if torso_mode == "full"
            else math.nan
        ),
        "torso_roll": math.atan2(float(np.dot(up, left_flat)), vertical),
        "body_yaw": math.atan2(
            float(np.dot(forward_flat, CAMERA_RIGHT)),
            float(np.dot(forward_flat, CAMERA_TOWARD_VIEWER)),
        ),
        "head_yaw": math.atan2(head[1], head[0]),
        "head_pitch": math.atan2(head[2], math.hypot(head[0], head[1])),
    }
    for side, outward in (("left", 1.0), ("right", -1.0)):
        upper_arm = segments.vector(side_landmark(side, "SHOULDER"), side_landmark(side, "ELBOW"))
        forearm = segments.vector(side_landmark(side, "ELBOW"), side_landmark(side, "WRIST"))
        thigh = segments.vector(side_landmark(side, "HIP"), side_landmark(side, "KNEE"))
        shin = segments.vector(side_landmark(side, "KNEE"), side_landmark(side, "ANKLE"))
        values[f"{side}_shoulder_elevation"], values[f"{side}_shoulder_plane"] = _elevation(
            upper_arm, outward
        )
        values[f"{side}_elbow_flexion"] = _angle_between(upper_arm, forearm)
        values[f"{side}_hip_flexion"], values[f"{side}_hip_abduction"] = _raise_angles(
            thigh, outward
        )
        values[f"{side}_knee_flexion"] = _angle_between(thigh, shin)
        for name, vector in (
            ("upper_arm", upper_arm),
            ("forearm", forearm),
            ("thigh", thigh),
            ("shin", shin),
        ):
            limbs[f"{side}_{name}"] = _unit(vector)
    return JointAngles(**values), LimbDirections(**limbs)


def build_skeleton(
    pose: PoseFrame,
    config: SkeletonConfig,
    landmark_threshold: float,
    previous: HumanSkeleton | None = None,
) -> HumanSkeleton | None:
    """The normalized skeleton, or None if the shoulders aren't reliably visible."""
    confident = pose.confidence >= config.min_torso_confidence
    if not pose.detected or not all(confident[i] for i in _SHOULDERS):
        return None
    world = pose.world_points
    shoulder_mid = (world[L.LEFT_SHOULDER] + world[L.RIGHT_SHOULDER]) / 2.0
    shoulder_width = float(np.linalg.norm(world[L.LEFT_SHOULDER] - world[L.RIGHT_SHOULDER]))
    torso_mode: TorsoMode = "full" if all(confident[i] for i in _HIPS) else "upper"
    if torso_mode == "full":
        hip_mid = (world[L.LEFT_HIP] + world[L.RIGHT_HIP]) / 2.0
        up = _unit(shoulder_mid - hip_mid)
        across = (world[L.LEFT_HIP] - world[L.RIGHT_HIP]) + (
            world[L.LEFT_SHOULDER] - world[L.RIGHT_SHOULDER]
        )
        left = _unit(across - np.dot(across, up) * up)
    else:
        left = _unit(world[L.LEFT_SHOULDER] - world[L.RIGHT_SHOULDER])
        up = _unit(CAMERA_UP - np.dot(CAMERA_UP, left) * left)
        hip_mid = shoulder_mid - up * config.upper_body_torso_ratio * shoulder_width
    if np.any(np.isnan(up)) or np.any(np.isnan(left)):
        return None
    body_to_camera = np.column_stack([np.cross(left, up), left, up])
    positions = (world - hip_mid) @ body_to_camera
    trusted = pose.confidence >= landmark_threshold
    angles, limbs = _joint_angles(_Segments(positions, trusted), body_to_camera, torso_mode)

    width, height = pose.image_size
    image = pose.image_points
    shoulder_image = (image[L.LEFT_SHOULDER] + image[L.RIGHT_SHOULDER]) / 2.0
    if torso_mode == "full":
        root_image = (image[L.LEFT_HIP] + image[L.RIGHT_HIP]) / 2.0
        torso_pixels = (shoulder_image - root_image) * np.array([width, height])
    else:
        # Scale the image shoulder width the same way the metric hips were placed.
        across_pixels = (image[L.LEFT_SHOULDER] - image[L.RIGHT_SHOULDER]) * np.array(
            [width, height]
        )
        torso_pixels = np.array(
            [0.0, config.upper_body_torso_ratio * np.linalg.norm(across_pixels)]
        )
        root_image = shoulder_image + torso_pixels / np.array([width, height])

    velocities = root_velocity = None
    if previous is not None and pose.timestamp > previous.timestamp:
        dt = pose.timestamp - previous.timestamp
        velocities = (positions - previous.positions) / dt
        root_velocity = (root_image - previous.root_image) / dt
    return HumanSkeleton(
        timestamp=pose.timestamp,
        positions=positions,
        confidence=pose.confidence.copy(),
        body_to_camera=body_to_camera,
        shoulder_width=shoulder_width,
        torso_length=float(np.linalg.norm(shoulder_mid - hip_mid)),
        image_size=pose.image_size,
        root_image=root_image,
        torso_image_length=float(np.linalg.norm(torso_pixels)) / height,
        angles=angles,
        limbs=limbs,
        velocities=velocities,
        root_image_velocity=root_velocity,
        stale=pose.stale,
        torso_mode=torso_mode,
    )
