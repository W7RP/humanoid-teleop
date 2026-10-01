from __future__ import annotations

import math

import numpy as np
import pytest

from humanoid_teleop.common.math import quat_normalize, quat_to_rotmat, tilt_angle, yaw_angle


def _axis_angle_quat(axis: list[float], angle: float) -> np.ndarray:
    unit = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    return np.concatenate([[math.cos(angle / 2)], math.sin(angle / 2) * unit])


def test_identity_quaternion_gives_identity_matrix() -> None:
    np.testing.assert_allclose(quat_to_rotmat(np.array([1.0, 0, 0, 0])), np.eye(3))


def test_rotation_about_z_maps_x_to_y() -> None:
    rot = quat_to_rotmat(_axis_angle_quat([0, 0, 1], math.pi / 2))
    np.testing.assert_allclose(rot @ np.array([1.0, 0, 0]), [0, 1, 0], atol=1e-12)


def test_rotation_matrices_are_orthonormal() -> None:
    rng = np.random.default_rng(0)
    for _ in range(100):
        rot = quat_to_rotmat(rng.normal(size=4))
        np.testing.assert_allclose(rot @ rot.T, np.eye(3), atol=1e-12)
        assert np.linalg.det(rot) == pytest.approx(1.0)


def test_unnormalized_quaternion_is_normalized() -> None:
    q = _axis_angle_quat([1, 2, 3], 0.7)
    np.testing.assert_allclose(quat_to_rotmat(5.0 * q), quat_to_rotmat(q))


def test_zero_quaternion_raises() -> None:
    with pytest.raises(ValueError, match="zero quaternion"):
        quat_normalize(np.zeros(4))


@pytest.mark.parametrize("angle", [0.0, 0.3, math.pi / 2, 2.5, math.pi])
@pytest.mark.parametrize("axis", [[1, 0, 0], [0, 1, 0], [1, 1, 0]])
def test_tilt_angle_of_horizontal_axis_rotation(axis: list[float], angle: float) -> None:
    assert tilt_angle(_axis_angle_quat(axis, angle)) == pytest.approx(angle, abs=1e-6)


def test_yaw_does_not_tilt() -> None:
    assert tilt_angle(_axis_angle_quat([0, 0, 1], 2.0)) == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize("yaw", [0.0, 0.5, -2.0, 3.0])
def test_yaw_angle_ignores_pitch(yaw: float) -> None:
    q_yaw = _axis_angle_quat([0, 0, 1], yaw)
    q_pitch = _axis_angle_quat([0, 1, 0], 0.3)
    w1, x1, y1, z1 = q_yaw
    w2, x2, y2, z2 = q_pitch
    combined = np.array(
        [  # yaw then pitch about the body y-axis
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ]
    )
    assert yaw_angle(combined) == pytest.approx(yaw)
