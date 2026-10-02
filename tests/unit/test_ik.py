from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np
import pytest

from humanoid_teleop.common.config import AppConfig
from humanoid_teleop.kinematics.robot_model import KinematicModel
from humanoid_teleop.retargeting.ik import (
    IKSettings,
    InverseKinematics,
    PositionTask,
    solve_with_restarts,
)

OFFSET = np.array([0.06, 0.0, 0.0])
SHOULDER = np.array([0.004, 0.141, 0.245])  # left shoulder roll origin, torso frame
REACH = 0.429


@pytest.fixture
def arm(kinematics: KinematicModel) -> np.ndarray:
    names = kinematics.robot.joint_names
    return np.array(
        [
            i
            for i, n in enumerate(names)
            if n.startswith("left_") and any(p in n for p in ("shoulder", "elbow", "wrist"))
        ]
    )


def _solver(
    config: AppConfig,
    kinematics: KinematicModel,
    arm: np.ndarray,
    posture: np.ndarray,
    **changes: Any,
) -> InverseKinematics:
    settings = dataclasses.replace(IKSettings(**vars(config.retargeting.ik)), **changes)
    return InverseKinematics(
        kinematics, arm, kinematics.body_id("torso_link"), posture[arm], settings
    )


def _task(kinematics: KinematicModel, target: list[float]) -> list[PositionTask]:
    return [PositionTask(kinematics.body_id("left_wrist_yaw_link"), OFFSET, np.array(target), 1.0)]


@pytest.mark.parametrize(
    "target", [[0.35, 0.15, 0.25], [0.0, 0.5, 0.25], [0.2, 0.3, -0.05], [0.3, -0.1, 0.2]]
)
def test_reachable_targets_are_reached_within_limits(
    config: AppConfig,
    kinematics: KinematicModel,
    arm: np.ndarray,
    posture: np.ndarray,
    target: list[float],
) -> None:
    result = _solver(config, kinematics, arm, posture).solve(
        _task(kinematics, target), posture[arm], posture
    )
    assert result.reached and result.errors[0] < config.retargeting.ik.tolerance
    robot = kinematics.robot
    assert np.all(result.joint_positions >= robot.position_lower[arm])
    assert np.all(result.joint_positions <= robot.position_upper[arm])


def test_unreachable_target_gives_the_closest_reach(
    config: AppConfig, kinematics: KinematicModel, arm: np.ndarray, posture: np.ndarray
) -> None:
    target = np.array([1.0, 0.2, 0.2])
    result = _solver(config, kinematics, arm, posture, max_iterations=200).solve(
        _task(kinematics, list(target)), posture[arm], posture
    )
    assert not result.reached
    # Best possible: the straight arm pointing at the target.
    assert result.errors[0] == pytest.approx(np.linalg.norm(target - SHOULDER) - REACH, abs=0.01)


def test_posture_pull_stays_out_of_the_task(
    config: AppConfig, kinematics: KinematicModel, arm: np.ndarray, posture: np.ndarray
) -> None:
    """The null-space projection must not pull a stretched arm off its target."""
    target = [0.0, 0.14 + 0.95 * REACH, 0.245]  # nearly full sideways reach
    with_pull = _solver(config, kinematics, arm, posture, posture_weight=0.3).solve(
        _task(kinematics, target), posture[arm], posture
    )
    assert with_pull.errors[0] < 0.01


def test_a_failing_warm_start_falls_back_to_a_restart_that_solves(
    config: AppConfig, kinematics: KinematicModel, arm: np.ndarray, posture: np.ndarray
) -> None:
    tasks = _task(kinematics, [0.0, 0.14, 0.62])  # straight overhead
    good = _solver(config, kinematics, arm, posture).solve(tasks, posture[arm], posture)
    assert good.reached
    # Two iterations from the hanging arm can't get there: the warm start fails.
    short = _solver(config, kinematics, arm, posture, max_iterations=2)
    stuck = short.solve(tasks, posture[arm], posture)
    assert stuck.errors[0] > 0.02
    result = solve_with_restarts(short, tasks, [posture[arm], good.joint_positions], posture, 0.02)
    assert result.errors[0] < 0.02


def test_a_restart_that_does_not_solve_is_not_taken(
    config: AppConfig, kinematics: KinematicModel, arm: np.ndarray, posture: np.ndarray
) -> None:
    """Switching branches for a merely smaller miss would make the arm jump."""
    tasks = _task(kinematics, [1.0, 0.2, 0.2])  # unreachable from any start
    solver = _solver(config, kinematics, arm, posture, max_iterations=5)
    first = solver.solve(tasks, posture[arm], posture)
    result = solve_with_restarts(solver, tasks, [posture[arm], posture[arm] + 0.8], posture, 0.02)
    np.testing.assert_allclose(result.joint_positions, first.joint_positions)


def test_good_warm_start_is_kept(
    config: AppConfig, kinematics: KinematicModel, arm: np.ndarray, posture: np.ndarray
) -> None:
    solver = _solver(config, kinematics, arm, posture)
    tasks = _task(kinematics, [0.3, 0.2, 0.1])
    warm = solver.solve(tasks, posture[arm], posture)
    other = posture[arm] + 1.0
    result = solve_with_restarts(solver, tasks, [warm.joint_positions, other], posture, 0.02)
    np.testing.assert_allclose(result.joint_positions, warm.joint_positions, atol=1e-6)
