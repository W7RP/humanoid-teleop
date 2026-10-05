"""Small rotation helpers for the estimator (quaternions are (w, x, y, z))."""

from __future__ import annotations

import math

import numpy as np

from humanoid_teleop.common.math import FloatArray


def cross(a: FloatArray, b: FloatArray) -> FloatArray:
    """3-vector cross product (np.cross costs ~30 us per call in its generality)."""
    return np.array(
        [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
    )


def skew(v: FloatArray) -> FloatArray:
    """[v]x: skew(v) @ u == cross(v, u)."""
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


def quat_multiply(a: FloatArray, b: FloatArray) -> FloatArray:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ]
    )


def quat_exp(rotation: FloatArray) -> FloatArray:
    """The quaternion of a rotation vector (axis times angle)."""
    angle = float(np.linalg.norm(rotation))
    if angle < 1e-12:
        q = np.array([1.0, *(0.5 * rotation)])
        return np.asarray(q / np.linalg.norm(q))
    axis = rotation / angle
    return np.array([math.cos(angle / 2.0), *(math.sin(angle / 2.0) * axis)])


def tilt_from_gravity(accelerometer: FloatArray) -> FloatArray:
    """The heading-free orientation whose 'up' matches a specific-force reading."""
    up = accelerometer / np.linalg.norm(accelerometer)
    axis = np.cross(up, [0.0, 0.0, 1.0])  # turns the body's view of up onto world z
    norm = float(np.linalg.norm(axis))
    if norm < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0])
    angle = math.acos(float(np.clip(up[2], -1.0, 1.0)))
    return quat_exp(axis / norm * angle)
