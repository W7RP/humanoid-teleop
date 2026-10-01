from __future__ import annotations

import numpy as np
import pytest

from humanoid_teleop.control.joint_controller import JointPDController, JointTargets


def _pd(kp: float = 100.0, kd: float = 2.0) -> JointPDController:
    return JointPDController(
        kp=np.full(2, kp),
        kd=np.full(2, kd),
        position_lower=np.array([-1.0, -1.0]),
        position_upper=np.array([1.0, 1.0]),
        torque_limits=np.array([50.0, 50.0]),
    )


def test_no_error_gives_no_torque() -> None:
    torques = _pd().torques(
        JointTargets.hold(np.array([0.3, -0.2])), np.array([0.3, -0.2]), np.zeros(2)
    )
    np.testing.assert_array_equal(torques, 0.0)


def test_pd_law() -> None:
    targets = JointTargets(np.array([0.5, 0.0]), np.array([0.0, 1.0]), np.array([1.0, -2.0]))
    torques = _pd().torques(targets, q=np.array([0.4, 0.0]), qd=np.array([0.5, 0.0]))
    # kp * dq + kd * dqd + ff
    np.testing.assert_allclose(torques, [100 * 0.1 + 2 * -0.5 + 1.0, 2 * 1.0 - 2.0])


def test_targets_outside_the_joint_range_are_clamped() -> None:
    # Target 5 rad is clamped to the 1 rad limit: 40 * 1, not 40 * 5 (= 200, then 50).
    torques = _pd(kp=40.0).torques(
        JointTargets.hold(np.array([5.0, -5.0])), np.zeros(2), np.zeros(2)
    )
    np.testing.assert_allclose(torques, [40.0, -40.0])


def test_torques_are_clamped_to_actuator_limits() -> None:
    torques = _pd(kp=1000.0).torques(
        JointTargets.hold(np.array([1.0, -1.0])), np.zeros(2), np.zeros(2)
    )
    np.testing.assert_array_equal(torques, [50.0, -50.0])


def test_invalid_construction() -> None:
    with pytest.raises(ValueError, match="same shape"):
        JointPDController(np.ones(2), np.ones(3), np.zeros(2), np.ones(2), np.ones(2))
    with pytest.raises(ValueError, match="non-negative"):
        _pd(kp=-1.0)
