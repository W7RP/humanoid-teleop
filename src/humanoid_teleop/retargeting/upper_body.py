"""Upper-body teleoperation: skeleton -> goals -> IK -> joint targets.

The output is a full-length joint-target vector with NaN for every joint the
operator doesn't drive. The controller fills those from the standing posture,
so balance and legs stay under its own authority.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from humanoid_teleop.common.config import RetargetingConfig
from humanoid_teleop.common.math import FloatArray
from humanoid_teleop.kinematics.robot_model import KinematicModel
from humanoid_teleop.motion.human_skeleton import HumanSkeleton
from humanoid_teleop.retargeting.ik import (
    IKResult,
    IKSettings,
    InverseKinematics,
    PositionTask,
    solve_with_restarts,
)
from humanoid_teleop.retargeting.mappings import (
    ArmGeometry,
    KeepOutBox,
    keep_out_boxes,
    measure_arm,
    push_out,
)
from humanoid_teleop.retargeting.retargeter import ArmGoal, Retargeter, UpperBodyGoal

STRAIGHT_ELBOW = math.pi / 2  # G1 elbow angle with the forearm in line (0 = bent 90 deg)
_SEED_TRIES = 8  # random starts used once, at start-up, to find each seed posture
_SEED_REACH = 0.9  # seed targets at this fraction of the arm's reach


@dataclass(frozen=True)
class ArmSolution:
    goal_hand: FloatArray
    goal_elbow: FloatArray
    ik: IKResult


@dataclass(frozen=True)
class TeleopResult:
    timestamp: float
    joint_targets: FloatArray  # NaN where the standing posture should apply
    goal: UpperBodyGoal
    arms: dict[str, ArmSolution]  # only the arms that were driven


class UpperBodyTeleop:
    def __init__(
        self,
        kinematics: KinematicModel,
        config: RetargetingConfig,
        posture: FloatArray,
    ) -> None:
        robot = kinematics.robot
        self._kin = kinematics
        self._robot = robot
        self._config = config
        self._posture = np.asarray(posture, dtype=np.float64)
        self._torso = kinematics.body_id(config.torso_body)
        # Segment lengths are measured with the arms hanging straight.
        straight = self._posture.copy()
        for i, name in enumerate(robot.joint_names):
            if any(p in name for p in ("shoulder", "wrist")):
                straight[i] = 0.0
            elif "elbow" in name:
                straight[i] = STRAIGHT_ELBOW
        self._arms = {
            side: measure_arm(kinematics, side, arm, self._torso, straight)
            for side, arm in (("left", config.left_arm), ("right", config.right_arm))
        }
        settings = IKSettings(**vars(config.ik))
        self._solvers = {
            side: InverseKinematics(
                kinematics, arm.joints, self._torso, self._posture[arm.joints], settings
            )
            for side, arm in self._arms.items()
        }
        self._seeds = {side: self._find_seeds(side) for side in self._arms}
        self._previous = {
            side: self._posture[arm.joints].copy() for side, arm in self._arms.items()
        }
        self._keep_out = self._boxes(self._posture)
        self._retargeter = Retargeter(config, self._arms)
        self._waist = {
            axis: robot.joint_index(f"waist_{axis}_joint") for axis in ("yaw", "roll", "pitch")
        }

    @property
    def arms(self) -> dict[str, ArmGeometry]:
        return self._arms

    @property
    def keep_out(self) -> list[KeepOutBox]:
        return self._keep_out

    def hand_errors(self, result: TeleopResult, joint_positions: FloatArray) -> dict[str, float]:
        """Distance (m) from each driven hand goal to the robot's actual hand.

        Measured in the torso frame with the measured joint angles, so it
        includes IK residual, controller tracking error and physical contact.
        """
        # Goals and the measured hand are both in the torso frame (the retargeter
        # already folded the look-around waist yaw into the goals).
        self._kin.set_configuration(joint_positions)
        errors = {}
        for side, solution in result.arms.items():
            arm = self._arms[side]
            hand = self._kin.point(arm.hand_body, arm.hand_offset, self._torso)
            errors[side] = float(np.linalg.norm(hand - solution.goal_hand))
        return errors

    def reset(self) -> None:
        for side, arm in self._arms.items():
            self._previous[side] = self._posture[arm.joints].copy()

    def update(self, skeleton: HumanSkeleton, stance: FloatArray | None = None) -> TeleopResult:
        """Joint targets for ``skeleton``; ``stance`` is the leg posture (e.g. crouched)."""
        base = self._posture if stance is None else np.asarray(stance, dtype=np.float64)
        goal = self._retargeter.goal(skeleton)
        targets = np.full(self._robot.num_joints, np.nan)
        for axis, value in (
            ("yaw", goal.waist_yaw),
            ("roll", goal.waist_roll),
            ("pitch", goal.waist_pitch),
        ):
            if value is not None:
                targets[self._waist[axis]] = value
        # Keep-out boxes where the hips will be relative to the torso.
        # (and of the thighs, which come forward as the robot crouches).
        waist_configuration = np.where(np.isnan(targets), base, targets)
        self._keep_out = self._boxes(waist_configuration)
        solutions: dict[str, ArmSolution] = {}
        for side, arm in self._arms.items():
            raw = goal.arm(side)
            if raw is None:
                continue
            outward = 1.0 if side == "left" else -1.0
            arm_goal = ArmGoal(
                elbow=push_out(raw.elbow, self._keep_out, outward),
                hand=push_out(raw.hand, self._keep_out, outward),
            )
            tasks = [
                PositionTask(arm.hand_body, arm.hand_offset, arm_goal.hand, 1.0),
                PositionTask(
                    arm.elbow_body, np.zeros(3), arm_goal.elbow, self._config.elbow_weight
                ),
            ]
            starts = [self._previous[side], *self._seeds[side]]
            result = solve_with_restarts(
                self._solvers[side], tasks, starts, self._posture, self._config.ik.restart_threshold
            )
            self._previous[side] = result.joint_positions
            targets[arm.joints] = result.joint_positions
            solutions[side] = ArmSolution(arm_goal.hand, arm_goal.elbow, result)
        return TeleopResult(goal.timestamp, targets, goal, solutions)

    def _boxes(self, configuration: FloatArray) -> list[KeepOutBox]:
        c = self._config
        return keep_out_boxes(self._kin, c.keep_out, self._torso, configuration, c.keep_out_margin)

    def _find_seeds(self, side: str) -> list[FloatArray]:
        """Arm postures for hard-to-reach directions, found once by random restarts.

        From the hanging rest posture the solver can stall short of an
        overhead target (a local minimum); starting from one of these doesn't.
        """
        arm = self._arms[side]
        solver = self._solvers[side]
        rng = np.random.default_rng(0)
        lower = self._robot.position_lower[arm.joints]
        upper = self._robot.position_upper[arm.joints]
        outward = 1.0 if side == "left" else -1.0
        seeds = []
        for direction in ((0.0, 0.0, 1.0), (0.0, outward, 0.0), (1.0, 0.0, 0.0)):
            target = arm.shoulder + _SEED_REACH * arm.reach * np.array(direction)
            task = [PositionTask(arm.hand_body, arm.hand_offset, target, 1.0)]
            starts = [rng.uniform(lower, upper) for _ in range(_SEED_TRIES)]
            best = min(
                (solver.solve(task, start, self._posture) for start in starts),
                key=lambda result: result.errors[0],
            )
            seeds.append(best.joint_positions)
        return seeds
