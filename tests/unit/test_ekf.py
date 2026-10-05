from __future__ import annotations

import math

import numpy as np
import pytest

from humanoid_teleop.common.config import AppConfig
from humanoid_teleop.common.math import quat_to_rotmat
from humanoid_teleop.estimation.ekf import LeggedEkf
from humanoid_teleop.estimation.rotations import (
    cross,
    quat_exp,
    quat_multiply,
    skew,
    tilt_from_gravity,
)

G = 9.81
DT = 0.002


def test_rotation_helpers_agree_with_each_other() -> None:
    a, b = np.array([0.3, -1.2, 0.5]), np.array([2.0, 0.1, -0.7])
    np.testing.assert_allclose(cross(a, b), np.cross(a, b))
    np.testing.assert_allclose(skew(a) @ b, np.cross(a, b))
    turn = quat_exp(np.array([0.0, 0.0, math.pi / 2]))
    np.testing.assert_allclose(quat_to_rotmat(turn) @ [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], atol=1e-12)
    twice = quat_multiply(turn, turn)
    np.testing.assert_allclose(
        quat_to_rotmat(twice) @ [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], atol=1e-12
    )


def test_tilt_from_gravity_inverts_the_accelerometer_reading() -> None:
    true = quat_exp(np.array([0.2, -0.1, 0.0]))
    reading = quat_to_rotmat(true).T @ [0.0, 0.0, G]
    estimated = quat_to_rotmat(tilt_from_gravity(reading))
    np.testing.assert_allclose(estimated[:, 2], quat_to_rotmat(true)[:, 2], atol=1e-9)


def _standing(ekf: LeggedEkf, true_q: np.ndarray, steps: int, gyro: np.ndarray) -> None:
    """A still robot, one foot 0.7 m below and 0.1 m beside the IMU."""
    rotation = quat_to_rotmat(true_q)
    foot = np.array([0.0, 0.1, -0.7])
    anchor = np.zeros(3) + rotation @ foot
    reading = rotation.T @ [0.0, 0.0, G]
    for _ in range(steps):
        ekf.predict(gyro, reading, DT)
        ekf.correct_foot(anchor, foot, np.zeros(3), gyro)


def test_a_stance_foot_corrects_a_wrong_tilt(config: AppConfig) -> None:
    ekf = LeggedEkf(config.estimation.ekf, G)
    true_q = quat_exp(np.array([0.05, 0.0, 0.0]))
    ekf.reset(np.zeros(3), np.array([0.0, 0.0, G]))  # starts level: 2.9 deg off
    _standing(ekf, true_q, 1000, np.zeros(3))
    error = math.degrees(
        math.acos(quat_to_rotmat(ekf.orientation)[:, 2] @ quat_to_rotmat(true_q)[:, 2])
    )
    assert error < 0.2
    np.testing.assert_allclose(ekf.velocity, 0.0, atol=1e-3)


def test_standing_still_teaches_the_yaw_rate_bias(config: AppConfig) -> None:
    ekf = LeggedEkf(config.estimation.ekf, G)
    ekf.reset(np.zeros(3), np.array([0.0, 0.0, G]))
    bias = np.array([0.0, 0.0, 0.004])
    estimates = []
    for _ in range(4000):  # 8 s; the prior (0.001 rad/s) is deliberately tight
        ekf.predict(bias, np.array([0.0, 0.0, G]), DT)
        ekf.correct_zero_rate(bias)
        estimates.append(ekf.gyro_bias[2])
    assert estimates[999] == pytest.approx(0.004, rel=0.15)  # 2 s: most of it
    assert estimates[-1] == pytest.approx(0.004, abs=2e-4)


def test_covariance_stays_symmetric_and_positive(config: AppConfig) -> None:
    ekf = LeggedEkf(config.estimation.ekf, G)
    ekf.reset(np.zeros(3), np.array([0.0, 0.0, G]))
    _standing(ekf, quat_exp(np.array([0.02, -0.03, 0.4])), 500, np.array([0.01, -0.02, 0.03]))
    np.testing.assert_allclose(ekf.covariance, ekf.covariance.T, atol=1e-12)
    assert np.min(np.linalg.eigvalsh(ekf.covariance)) > 0.0
