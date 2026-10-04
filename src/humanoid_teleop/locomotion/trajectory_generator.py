"""Reference trajectories: centre of pressure, capture point, COM and swing foot.

CoP plan: double support moves the CoP linearly from the previous stance
foot to the next, single support holds it on the stance foot; after the
planned steps it moves to between the feet and stays.

Capture point (DCM): with the linear inverted pendulum, xi' = omega (xi - p).
Integrating backward from the final resting point, exactly for a CoP held
constant over each sample,

    xi[k] = p[k] + (xi[k+1] - p[k]) exp(-omega dt)

gives the DCM that ends at rest over the plan. The COM reference follows
c' = omega (xi - c), integrated forward each control step.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from humanoid_teleop.common.math import FloatArray
from humanoid_teleop.locomotion.footstep_planner import Foothold, Footstep, rotation, wrap


def foothold_center(foot: Foothold, forward_offset: float) -> FloatArray:
    return np.asarray(foot.position[:2] + rotation(foot.yaw) @ np.array([forward_offset, 0.0]))


@dataclass(frozen=True)
class DcmPlan:
    cop: FloatArray  # (N, 2) per control step from the start of the current step
    dcm: FloatArray  # (N, 2)

    def at(self, index: int) -> tuple[FloatArray, FloatArray]:
        i = min(max(index, 0), len(self.cop) - 1)
        return self.cop[i], self.dcm[i]


def plan_dcm(
    feet: dict[str, Foothold],
    stance: str,
    steps: Sequence[Footstep],
    start_cop: FloatArray,
    *,
    dt: float,
    omega: float,
    double_support: float,
    single_support: float,
    forward_offset: float,
    rest_time: float,
) -> DcmPlan:
    n_ds, n_ss = round(double_support / dt), round(single_support / dt)
    support, side, start = dict(feet), stance, np.asarray(start_cop, dtype=np.float64)
    points: list[FloatArray] = []
    for step in steps:
        here = foothold_center(support[side], forward_offset)
        points += [start + (here - start) * (i + 1) / n_ds for i in range(n_ds)]
        points += [here] * n_ss
        support[step.side] = step.target
        start, side = here, step.side
    final = (
        foothold_center(support["left"], forward_offset)
        + foothold_center(support["right"], forward_offset)
    ) / 2.0
    points += [start + (final - start) * (i + 1) / n_ds for i in range(n_ds)]
    points += [final] * round(rest_time / dt)
    cop = np.array(points)
    dcm = np.empty_like(cop)
    dcm[-1] = cop[-1]
    decay = math.exp(-omega * dt)
    for k in range(len(cop) - 2, -1, -1):
        dcm[k] = cop[k] + (dcm[k + 1] - cop[k]) * decay
    return DcmPlan(cop, dcm)


def swing_foot(
    source: Foothold, target: Foothold, progress: float, height: float, sink: float
) -> Foothold:
    """Cosine-blended path with a sine lift; ends ``sink`` below the floor so it touches down.

    ``progress`` may exceed 1 for a late touchdown: the foot keeps lowering.
    """
    u = min(progress, 1.0)
    blend = 0.5 - 0.5 * math.cos(math.pi * u)
    position = source.position + (target.position - source.position) * blend
    position = position.copy()
    position[2] = source.position[2] + height * math.sin(math.pi * u) - sink * progress * progress
    return Foothold(position, source.yaw + wrap(target.yaw - source.yaw) * blend)
