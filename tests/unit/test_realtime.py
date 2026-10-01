from __future__ import annotations

import pytest

from humanoid_teleop.app.realtime import RealTimeStepper

DT = 0.002


def test_sim_time_tracks_wall_time_over_many_frames() -> None:
    stepper = RealTimeStepper(DT, max_steps_per_frame=50)
    steps = sum(stepper.steps_for(1 / 60) for _ in range(600))  # 10 s of 60 Hz frames
    assert steps * DT == pytest.approx(10.0, abs=DT)


def test_fractional_steps_carry_between_frames() -> None:
    stepper = RealTimeStepper(DT, max_steps_per_frame=50)
    assert stepper.steps_for(0.0015) == 0
    assert stepper.steps_for(0.0015) == 1  # 3 ms pending -> one step, 1 ms carried
    assert stepper.steps_for(0.001) == 1


def test_exact_multiples_are_not_lost_to_rounding() -> None:
    stepper = RealTimeStepper(DT, max_steps_per_frame=50)
    assert stepper.steps_for(0.006) == 3


def test_speed_scales_steps() -> None:
    stepper = RealTimeStepper(DT, max_steps_per_frame=50, speed=2.0)
    assert stepper.steps_for(0.02) == 20
    stepper.speed = 0.5
    assert stepper.steps_for(0.02) == 5


def test_backlog_beyond_cap_is_dropped() -> None:
    stepper = RealTimeStepper(DT, max_steps_per_frame=50)
    assert stepper.steps_for(1.0) == 50
    assert stepper.steps_for(0.0) == 0  # no catch-up burst afterwards


def test_reset_clears_pending_time() -> None:
    stepper = RealTimeStepper(DT, max_steps_per_frame=50)
    stepper.steps_for(0.0019)
    stepper.reset()
    assert stepper.steps_for(0.0019) == 0


@pytest.mark.parametrize("speed", [0.0, -1.0])
def test_non_positive_speed_is_rejected(speed: float) -> None:
    with pytest.raises(ValueError, match="speed"):
        RealTimeStepper(DT, max_steps_per_frame=50, speed=speed)


def test_invalid_arguments_are_rejected() -> None:
    with pytest.raises(ValueError, match="timestep"):
        RealTimeStepper(0.0, max_steps_per_frame=50)
    with pytest.raises(ValueError, match="max_steps_per_frame"):
        RealTimeStepper(DT, max_steps_per_frame=0)
    with pytest.raises(ValueError, match="wall_elapsed"):
        RealTimeStepper(DT, max_steps_per_frame=50).steps_for(-0.1)
