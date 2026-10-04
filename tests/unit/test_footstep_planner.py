from __future__ import annotations

import math
from itertools import pairwise

import numpy as np
import pytest

from humanoid_teleop.common.config import AppConfig, EnvelopeConfig
from humanoid_teleop.common.types import GaitMode, LocomotionCommand
from humanoid_teleop.locomotion.footstep_planner import (
    Foothold,
    FootstepPlanner,
    StepVelocity,
    clamp_to_envelope,
    rotation,
    wrap,
)

ENVELOPE = EnvelopeConfig(
    forward_max=0.15,
    backward_max=0.1,
    lateral_max=0.1,
    yaw_rate_max=0.3,
    turning_threshold=0.05,
    turning_forward_max=0.1,
)


def _cmd(vx: float, vy: float = 0.0, wz: float = 0.0) -> LocomotionCommand:
    return LocomotionCommand(vx, vy, wz, GaitMode.WALK)


def test_envelope_limits_each_axis() -> None:
    clamped = clamp_to_envelope(_cmd(0.5, -0.4, 0.0), ENVELOPE)
    assert (clamped.forward_velocity, clamped.lateral_velocity) == (0.15, -0.1)
    assert clamp_to_envelope(_cmd(-0.5), ENVELOPE).forward_velocity == -0.1
    assert clamp_to_envelope(_cmd(0.1, 0.05), ENVELOPE) == _cmd(0.1, 0.05)


def test_turning_allows_only_slow_forward_walking() -> None:
    clamped = clamp_to_envelope(_cmd(0.5, 0.1, 1.0), ENVELOPE)
    assert clamped == _cmd(0.1, 0.0, 0.3)
    assert clamp_to_envelope(_cmd(-0.1, 0.0, -0.2), ENVELOPE) == _cmd(0.0, 0.0, -0.2)
    # Below the turning threshold a yaw rate is a correction, not a turn.
    assert clamp_to_envelope(_cmd(0.15, 0.1, 0.04), ENVELOPE) == _cmd(0.15, 0.1, 0.04)


def test_step_velocity_moves_toward_the_command_a_bounded_amount_per_step() -> None:
    velocity = StepVelocity((0.1, 0.1, 0.15))
    np.testing.assert_allclose(velocity.advance(_cmd(0.25, -0.05, 0.3)), [0.1, -0.05, 0.15])
    np.testing.assert_allclose(velocity.advance(_cmd(0.25, -0.05, 0.3)), [0.2, -0.05, 0.3])
    np.testing.assert_allclose(velocity.advance(LocomotionCommand.stand()), [0.1, 0.0, 0.15])
    assert not velocity.is_zero
    velocity.advance(LocomotionCommand.stand())
    assert velocity.is_zero


@pytest.fixture
def planner(config: AppConfig) -> FootstepPlanner:
    return FootstepPlanner(config.locomotion, ankle_height=0.03)


def _stance(config: AppConfig, yaw: float = 0.0) -> Foothold:
    """Left foot, half a step width left of the origin, facing ``yaw``."""
    offset = rotation(yaw) @ np.array([0.0, config.locomotion.step_width / 2.0])
    return Foothold(np.array([offset[0], offset[1], 0.03]), yaw)


def test_stepping_in_place_alternates_feet_at_the_step_width(
    planner: FootstepPlanner, config: AppConfig
) -> None:
    steps = planner.plan("left", _stance(config), np.zeros(3), 0.0, 4)
    assert [s.side for s in steps] == ["right", "left", "right", "left"]
    half = config.locomotion.step_width / 2.0
    for step in steps:
        expected = -half if step.side == "right" else half
        np.testing.assert_allclose(step.target.position, [0.0, expected, 0.03], atol=1e-12)
        assert step.target.yaw == 0.0


def test_walking_forward_advances_by_speed_times_step_period(
    planner: FootstepPlanner, config: AppConfig
) -> None:
    steps = planner.plan("left", _stance(config), np.array([0.1, 0.0, 0.0]), 0.0, 4)
    advance = 0.1 * planner.step_period
    xs = [s.target.position[0] for s in steps]
    np.testing.assert_allclose(xs, [advance, 2 * advance, 3 * advance, 3 * advance])
    # The last step closes the stance: it lands beside the previous foot.


def test_turning_rotates_the_heading_each_step_and_keeps_the_width(
    planner: FootstepPlanner, config: AppConfig
) -> None:
    yaw0 = math.pi - 0.1  # crossing +-pi on the way
    steps = planner.plan("left", _stance(config, yaw0), np.array([0.0, 0.0, 0.3]), yaw0, 3)
    turn = 0.3 * planner.step_period
    assert steps[0].target.yaw == pytest.approx(yaw0 + turn)
    assert steps[1].target.yaw == pytest.approx(yaw0 + 2 * turn)
    assert steps[2].target.yaw == pytest.approx(steps[1].target.yaw)  # closing step
    for a, b in pairwise(steps):
        across = np.linalg.norm(a.target.position[:2] - b.target.position[:2])
        assert across == pytest.approx(config.locomotion.step_width, rel=0.01)


def test_wrap_maps_into_minus_pi_to_pi() -> None:
    assert wrap(3 * math.pi / 2) == pytest.approx(-math.pi / 2)
    assert wrap(-3 * math.pi / 2) == pytest.approx(math.pi / 2)
    assert wrap(0.25) == pytest.approx(0.25)
