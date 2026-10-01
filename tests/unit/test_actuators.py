from __future__ import annotations

import numpy as np
import pytest

from humanoid_teleop.simulation.actuators import MotorModel

LIMIT, SPEED = 10.0, 20.0


def _motor() -> MotorModel:
    return MotorModel(np.array([LIMIT]), np.array([SPEED]), knee_fraction=0.5)


@pytest.mark.parametrize(
    ("velocity", "available"),
    [(0.0, LIMIT), (5.0, LIMIT), (10.0, LIMIT), (15.0, LIMIT / 2), (20.0, 0.0), (30.0, 0.0)],
)
def test_driving_torque_follows_the_torque_speed_curve(velocity: float, available: float) -> None:
    motor = _motor()
    assert motor.available_torque(np.array([100.0]), np.array([velocity]))[0] == pytest.approx(
        available
    )
    assert motor.available_torque(np.array([-100.0]), np.array([-velocity]))[0] == pytest.approx(
        -available
    )


@pytest.mark.parametrize("velocity", [0.5, 15.0, 25.0])
def test_braking_always_gets_full_torque(velocity: float) -> None:
    assert _motor().available_torque(np.array([-100.0]), np.array([velocity]))[0] == -LIMIT


def test_small_commands_pass_unchanged() -> None:
    assert _motor().available_torque(np.array([3.0]), np.array([12.0]))[0] == 3.0


def test_invalid_parameters() -> None:
    with pytest.raises(ValueError):
        MotorModel(np.array([1.0]), np.array([0.0]), 0.5)
    with pytest.raises(ValueError):
        MotorModel(np.array([1.0]), np.array([1.0]), 1.0)
    with pytest.raises(ValueError):
        MotorModel(np.array([1.0, 2.0]), np.array([1.0]), 0.5)
