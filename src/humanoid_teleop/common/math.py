"""Small rigid-body math helpers shared across subsystems.

Quaternions follow the MuJoCo convention: scalar first, ``(w, x, y, z)``.
"""

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


def quat_normalize(q: FloatArray) -> FloatArray:
    norm = float(np.linalg.norm(q))
    if norm == 0.0:
        raise ValueError("cannot normalize a zero quaternion")
    return np.asarray(q, dtype=np.float64) / norm


def quat_to_rotmat(q: FloatArray) -> FloatArray:
    """Rotation matrix whose columns are the body axes expressed in the world frame."""
    w, x, y, z = quat_normalize(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def tilt_angle(q: FloatArray) -> float:
    """Angle (rad) between the body z-axis and the world z-axis, in [0, pi]."""
    up_component = quat_to_rotmat(q)[2, 2]
    return float(np.arccos(np.clip(up_component, -1.0, 1.0)))


def yaw_angle(q: FloatArray) -> float:
    """Heading (rad) of the body x-axis projected onto the world xy-plane."""
    w, x, y, z = quat_normalize(q)
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
