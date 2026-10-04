from __future__ import annotations

import numpy as np
import pytest

from humanoid_teleop.control.targets import Stance, TargetShaper, TeleopCommand, desired_posture

STAND = np.array([0.0, 0.5, -0.2, 0.4])
CROUCH = np.array([0.0, 0.5, -0.7, 1.4])  # joints 2 and 3 are the legs
DRIVEN = np.array([True, True, False, False])
STANCE = Stance(STAND, CROUCH)


def test_stance_interpolates_and_clamps_depth() -> None:
    np.testing.assert_allclose(STANCE.posture(0.5), [0.0, 0.5, -0.45, 0.9])
    np.testing.assert_allclose(STANCE.posture(2.0), CROUCH)
    np.testing.assert_array_equal(STANCE.crouch_joints, [False, False, True, True])


def test_desired_posture_overlays_driven_joints_only() -> None:
    command = TeleopCommand(np.array([1.0, np.nan, 5.0, 5.0]), crouch_depth=1.0, timestamp=0.0)
    np.testing.assert_allclose(desired_posture(command, STANCE, DRIVEN), [1.0, 0.5, -0.7, 1.4])
    np.testing.assert_allclose(desired_posture(None, STANCE, DRIVEN), STAND)


def test_reference_ramps_at_per_joint_limits() -> None:
    shaper = TargetShaper(STAND, max_velocity=np.array([2.0, 2.0, 1.0, 1.0]))
    shaper.update(STAND, 0.0)
    reference = shaper.update(np.array([1.0, 0.5, -0.7, 1.4]), 0.1)
    np.testing.assert_allclose(reference, [0.2, 0.5, -0.3, 0.5])
    np.testing.assert_allclose(shaper.velocity, [2.0, 0.0, -1.0, 1.0])
    for k in range(2, 20):
        reference = shaper.update(np.array([1.0, 0.5, -0.7, 1.4]), 0.1 * k)
    np.testing.assert_allclose(reference, [1.0, 0.5, -0.7, 1.4])
    np.testing.assert_allclose(shaper.velocity, 0.0)


def test_returning_to_posture_is_a_ramp_and_reset_is_exact() -> None:
    shaper = TargetShaper(STAND, max_velocity=1.0)
    target = STAND + np.array([0.5, 0.0, 0.0, 0.0])
    for k in range(12):
        shaper.update(target, 0.1 * k)
    assert shaper.reference[0] == pytest.approx(0.5)
    assert shaper.update(STAND, 1.2)[0] == pytest.approx(0.4)
    shaper.reset()
    np.testing.assert_allclose(shaper.reference, STAND)


def test_invalid_velocity_is_rejected() -> None:
    with pytest.raises(ValueError):
        TargetShaper(STAND, max_velocity=np.array([1.0, 0.0, 1.0, 1.0]))


def test_speed_cap_lowers_every_joint_limit_for_one_update() -> None:
    shaper = TargetShaper(STAND, max_velocity=np.array([2.0, 2.0, 1.0, 1.0]))
    shaper.update(STAND, 0.0)
    capped = shaper.update(np.array([1.0, 0.5, -0.7, 1.4]), 0.1, speed_cap=0.5)
    np.testing.assert_allclose(capped, [0.05, 0.5, -0.25, 0.45])
    uncapped = shaper.update(np.array([1.0, 0.5, -0.7, 1.4]), 0.2)
    np.testing.assert_allclose(uncapped, [0.25, 0.5, -0.35, 0.55])
