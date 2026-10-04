from __future__ import annotations

import math

import numpy as np
import pytest

from humanoid_teleop.locomotion.footstep_planner import Foothold, Footstep
from humanoid_teleop.locomotion.trajectory_generator import plan_dcm, swing_foot

DT, OMEGA = 0.002, math.sqrt(9.81 / 0.68)
FEET = {
    "left": Foothold(np.array([0.0, 0.12, 0.03]), 0.0),
    "right": Foothold(np.array([0.0, -0.12, 0.03]), 0.0),
}


def _plan(steps: list[Footstep]):  # type: ignore[no-untyped-def]
    return plan_dcm(
        FEET,
        "left",
        steps,
        np.array([0.0, 0.0]),
        dt=DT,
        omega=OMEGA,
        double_support=0.2,
        single_support=0.4,
        forward_offset=0.02,
        rest_time=1.0,
    )


def test_dcm_follows_the_pendulum_dynamics_backward_from_rest() -> None:
    steps = [
        Footstep("right", Foothold(np.array([0.1, -0.12, 0.03]), 0.0)),
        Footstep("left", Foothold(np.array([0.1, 0.12, 0.03]), 0.0)),
    ]
    plan = _plan(steps)
    # Each sample satisfies xi[k+1] = p + (xi[k] - p) e^{omega dt}.
    growth = math.exp(OMEGA * DT)
    predicted = plan.cop[:-1] + (plan.dcm[:-1] - plan.cop[:-1]) * growth
    np.testing.assert_allclose(predicted, plan.dcm[1:], atol=1e-9)
    # It ends at rest between the final feet, CoP at the offset foot centres.
    np.testing.assert_allclose(plan.dcm[-1], [0.12, 0.0], atol=1e-6)


def test_single_support_cop_sits_on_the_stance_foot() -> None:
    plan = _plan([Footstep("right", Foothold(np.array([0.0, -0.12, 0.03]), 0.0))])
    mid_single = round((0.2 + 0.2) / DT)
    np.testing.assert_allclose(plan.at(mid_single)[0], [0.02, 0.12])
    # The double support ramps the CoP from the start point onto that foot.
    np.testing.assert_allclose(plan.at(round(0.1 / DT) - 1)[0], [0.01, 0.06])


def test_swing_lifts_mid_way_and_lands_below_the_floor() -> None:
    source = Foothold(np.array([0.0, -0.12, 0.03]), math.pi - 0.05)
    target = Foothold(np.array([0.2, -0.12, 0.03]), -math.pi + 0.05)
    start, middle, end = (swing_foot(source, target, u, 0.07, 0.01) for u in (0.0, 0.5, 1.0))
    np.testing.assert_allclose(start.position, source.position)
    assert middle.position[2] == pytest.approx(0.03 + 0.07 - 0.0025)
    assert middle.position[0] == pytest.approx(0.1)
    np.testing.assert_allclose(end.position[:2], target.position[:2])
    assert end.position[2] == pytest.approx(0.02)  # sink below the floor to make contact
    # Yaw takes the short way across +-pi.
    assert middle.yaw == pytest.approx(math.pi)
    assert end.yaw == pytest.approx(math.pi + 0.05)
    late = swing_foot(source, target, 1.2, 0.07, 0.01)
    assert late.position[2] < end.position[2]  # a late foot keeps reaching down
