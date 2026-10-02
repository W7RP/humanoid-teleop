from __future__ import annotations

import numpy as np
import pytest

from humanoid_teleop.control.targets import TargetShaper, UpperBodyCommand

POSTURE = np.array([0.0, 0.5, -0.2])
DRIVEN = np.array([True, True, False])


def test_reference_ramps_toward_the_command_at_the_velocity_limit() -> None:
    shaper = TargetShaper(POSTURE, DRIVEN, max_velocity=2.0)
    shaper.update(None, 0.0)
    command = UpperBodyCommand(np.array([1.0, np.nan, 5.0]), 0.0)
    reference = shaper.update(command, 0.1)
    np.testing.assert_allclose(reference, [0.2, 0.5, -0.2])  # 2 rad/s * 0.1 s; joint 2 not driven
    np.testing.assert_allclose(shaper.velocity, [2.0, 0.0, 0.0])
    for k in range(2, 12):
        reference = shaper.update(command, 0.1 * k)
    np.testing.assert_allclose(reference, [1.0, 0.5, -0.2])
    np.testing.assert_allclose(shaper.velocity, 0.0)


def test_dropping_the_command_eases_back_to_posture() -> None:
    shaper = TargetShaper(POSTURE, DRIVEN, max_velocity=1.0)
    shaper.update(UpperBodyCommand(np.array([0.5, 0.5, 0.0]), 0.0), 0.0)
    for k in range(1, 11):
        shaper.update(UpperBodyCommand(np.array([0.5, 0.5, 0.0]), 0.0), 0.1 * k)
    assert shaper.reference[0] == pytest.approx(0.5)
    reference = shaper.update(None, 1.1)
    assert reference[0] == pytest.approx(0.4)  # ramping back, not jumping
    shaper.reset()
    np.testing.assert_allclose(shaper.reference, POSTURE)


def test_invalid_velocity_is_rejected() -> None:
    with pytest.raises(ValueError):
        TargetShaper(POSTURE, DRIVEN, max_velocity=0.0)
