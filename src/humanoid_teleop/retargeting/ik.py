"""Numerical inverse kinematics: damped least squares with a null-space posture.

For a joint subset q (one arm), the weighted position tasks are stacked:
J = [sqrt(w_i) J_i], e = [sqrt(w_i) (target_i - p_i(q))]. Each iteration takes

    J#  = J^T (J J^T + lambda^2 I)^-1          (damped, for the task step)
    dq  = J# e + (I - pinv(J) J) mu (q_rest - q)

* lambda (damping) keeps steps finite near singularities, e.g. a straight arm;
* the second term pulls toward a rest posture only within the tasks' null
  space, so it uses redundancy (the wrists, the arm's swivel) without
  pulling the hand off its target;
* the step is scaled down as a whole if any joint would move more than
  max_step, and the result clamped to the joint limits shrunk by a margin;
  a joint pinned at a limit is dropped from the step (active set).

Unreachable targets are handled the same way: the solver converges to the
closest reachable configuration and reports the remaining error rather than
failing.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from humanoid_teleop.common.math import FloatArray
from humanoid_teleop.kinematics.robot_model import KinematicModel

# Singular values below this fraction of the largest count as zero (null space).
_PINV_RCOND = 1e-4
# The solve has stalled when the main error improves by less than this (m).
_STALL = 1e-5


@dataclass(frozen=True)
class PositionTask:
    body: int
    offset: FloatArray  # point in the body's frame
    target: FloatArray  # in the IK frame
    weight: float


@dataclass(frozen=True)
class IKSettings:
    max_iterations: int
    tolerance: float  # m, on the highest-weight task
    restart_threshold: float  # m: worse than this, solve_with_restarts tries other starts
    damping: float
    posture_weight: float  # gain (0..1) of the null-space pull toward the rest posture
    max_step: float  # rad per iteration, per joint
    limit_margin: float  # rad kept clear of each joint limit


@dataclass(frozen=True)
class IKResult:
    joint_positions: FloatArray  # the solved joints (subset order)
    errors: tuple[float, ...]  # remaining distance per task (m)
    iterations: int
    converged: bool  # stopped improving (or hit the tolerance) within max_iterations
    reached: bool  # main task within tolerance


class InverseKinematics:
    """Solves for a subset of joints with every other joint held fixed."""

    def __init__(
        self,
        kinematics: KinematicModel,
        joints: np.ndarray,
        frame: int,
        rest: FloatArray,
        settings: IKSettings,
    ) -> None:
        robot = kinematics.robot
        self._kin = kinematics
        self._joints = np.asarray(joints)
        self._frame = frame
        self._rest = np.asarray(rest, dtype=np.float64)
        self._settings = settings
        self._lower = robot.position_lower[self._joints] + settings.limit_margin
        self._upper = robot.position_upper[self._joints] - settings.limit_margin

    @property
    def joints(self) -> np.ndarray:
        return self._joints

    def _step(self, jacobian: FloatArray, residual: FloatArray, q: FloatArray) -> FloatArray:
        s = self._settings
        n = len(q)
        rows, cols = jacobian.shape
        if rows > cols:
            # More task rows than joints (a full foot pose from three points):
            # the identical damped solution, but inverting the smaller,
            # well-conditioned matrix.
            damped = np.linalg.solve(
                jacobian.T @ jacobian + s.damping**2 * np.eye(cols), jacobian.T
            )
        else:
            damped = jacobian.T @ np.linalg.inv(jacobian @ jacobian.T + s.damping**2 * np.eye(rows))
        # The projector must come from the exact pseudo-inverse: with the damped
        # one, J+ J is not a projector near singularities (a stretched arm), and
        # the posture pull leaks into the task and drags the hand off target.
        null_space = np.eye(n) - np.linalg.pinv(jacobian, rcond=_PINV_RCOND) @ jacobian
        return np.asarray(damped @ residual + null_space @ (s.posture_weight * (self._rest - q)))

    def solve(
        self, tasks: list[PositionTask], initial: FloatArray, full_configuration: FloatArray
    ) -> IKResult:
        """Joints for ``tasks`` from ``initial``; all other joints from ``full_configuration``."""
        s = self._settings
        q_full = np.array(full_configuration, dtype=np.float64)
        q = np.clip(np.asarray(initial, dtype=np.float64), self._lower, self._upper)
        main = int(np.argmax([task.weight for task in tasks]))
        errors: list[float] = []
        previous_error = np.inf
        for iteration in range(1, s.max_iterations + 1):
            q_full[self._joints] = q
            self._kin.set_configuration(q_full)
            rows, residuals = [], []
            errors = []
            for task in tasks:
                error = task.target - self._kin.point(task.body, task.offset, self._frame)
                errors.append(float(np.linalg.norm(error)))
                jacobian = self._kin.point_jacobian(
                    task.body, task.offset, self._frame, self._joints
                )
                rows.append(np.sqrt(task.weight) * jacobian)
                residuals.append(np.sqrt(task.weight) * error)
            reached = errors[main] < s.tolerance
            # Competing tasks (hand and elbow) may not be satisfiable together;
            # then the answer is the best compromise, found when progress stops.
            if reached or previous_error - errors[main] < _STALL:
                return IKResult(q, tuple(errors), iteration - 1, converged=True, reached=reached)
            previous_error = errors[main]
            jacobian = np.vstack(rows)
            residual = np.concatenate(residuals)
            step = self._step(jacobian, residual, q)
            # Active set: a joint at a limit and pushed further into it is taken out
            # of the problem, so the others make up for it instead of the clamp
            # silently discarding that part of the step.
            blocked = ((q <= self._lower) & (step < 0)) | ((q >= self._upper) & (step > 0))
            if blocked.any():
                step = self._step(jacobian * ~blocked, residual, q)
                step[blocked] = 0.0
            # Scale the whole step rather than clipping joints one by one: near a
            # singularity the step is large, and per-joint clipping would change
            # its direction and make the solver oscillate.
            largest = float(np.max(np.abs(step)))
            if largest > s.max_step:
                step *= s.max_step / largest
            q = np.clip(q + step, self._lower, self._upper)
        q_full[self._joints] = q
        self._kin.set_configuration(q_full)
        final = tuple(
            float(np.linalg.norm(t.target - self._kin.point(t.body, t.offset, self._frame)))
            for t in tasks
        )
        reached = final[main] < s.tolerance
        return IKResult(q, final, s.max_iterations, converged=reached, reached=reached)


def solve_with_restarts(
    solver: InverseKinematics,
    tasks: list[PositionTask],
    starts: list[FloatArray],
    full_configuration: FloatArray,
    restart_threshold: float,
) -> IKResult:
    """Solve from the first start; try the others only if that misses badly.

    The first start should be the previous solution (warm start), which tracks
    continuous motion smoothly. The others get out of local minima after a
    jump, such as an arm reappearing overhead after a detection dropout.

    A restart wins only if it actually solves the main task (within the
    threshold). A result that is merely less bad would switch the arm to a
    different solution branch, a visible jump, for no real gain.
    """
    if not starts:
        raise ValueError("solve_with_restarts needs at least one start")
    first = solver.solve(tasks, starts[0], full_configuration)
    if first.errors[0] <= restart_threshold:
        return first
    best = first
    for start in starts[1:]:
        result = solver.solve(tasks, start, full_configuration)
        if result.errors[0] <= restart_threshold and result.errors[0] < best.errors[0]:
            best = result
    return best
