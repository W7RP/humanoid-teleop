"""Whole-robot controllers: robot state in, joint torques out.

Three modes share one interface so the session can swap them live and
experiments can compare them:

* ``passive``  zero torque (Milestone 1 behaviour; the robot collapses)
* ``posture``  stiff joint PD to the standing posture, ankles included. It
               resists pushes only through joint stiffness.
* ``balance``  the same PD with soft ankles, plus the ankle-strategy balance
               controller commanding the centre of pressure.

Every mode reports the same balance assessment, so their behaviour can be
measured identically.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from humanoid_teleop.common.config import ControlConfig, JointGainRule, RobotConfig
from humanoid_teleop.common.joint_rules import apply_overrides, resolve_joint_values
from humanoid_teleop.common.math import FloatArray
from humanoid_teleop.common.types import RobotDescription, RobotState
from humanoid_teleop.control.balance import (
    AnkleJoints,
    BalanceAssessment,
    CopCommand,
    StandingBalanceController,
    assess_balance,
)
from humanoid_teleop.control.joint_controller import JointPDController, JointTargets


@dataclass(frozen=True)
class ControlOutput:
    torques: FloatArray
    balance: BalanceAssessment
    cop: CopCommand | None  # only the balance controller commands a CoP


class Controller(Protocol):
    @property
    def mode(self) -> str: ...

    def compute(self, state: RobotState) -> ControlOutput: ...


class PassiveController:
    mode = "passive"

    def __init__(self, control: ControlConfig, num_joints: int, gravity: float) -> None:
        self._control = control
        self._zero = np.zeros(num_joints)
        self._gravity = gravity

    def compute(self, state: RobotState) -> ControlOutput:
        balance = assess_balance(state, self._control.balance, self._gravity)
        return ControlOutput(self._zero.copy(), balance, None)


class PostureController:
    mode = "posture"

    def __init__(
        self, control: ControlConfig, pd: JointPDController, posture: FloatArray, gravity: float
    ) -> None:
        self._control = control
        self._pd = pd
        self._targets = JointTargets.hold(posture)
        self._gravity = gravity

    def compute(self, state: RobotState) -> ControlOutput:
        balance = assess_balance(state, self._control.balance, self._gravity)
        torques = self._pd.torques(self._targets, state.joint_positions, state.joint_velocities)
        return ControlOutput(torques, balance, None)


class BalanceController:
    mode = "balance"

    def __init__(
        self,
        control: ControlConfig,
        pd: JointPDController,
        posture: FloatArray,
        balance: StandingBalanceController,
        gravity: float,
    ) -> None:
        self._control = control
        self._pd = pd
        self._posture = posture
        self._balance = balance
        self._gravity = gravity

    def compute(self, state: RobotState) -> ControlOutput:
        assessment = assess_balance(state, self._control.balance, self._gravity)
        cop = self._balance.command(state, assessment)
        targets = JointTargets(self._posture, np.zeros_like(self._posture), cop.ankle_torques)
        torques = self._pd.torques(targets, state.joint_positions, state.joint_velocities)
        return ControlOutput(torques, assessment, cop)


def standing_posture(
    control: ControlConfig, robot: RobotDescription, keyframe: FloatArray
) -> FloatArray:
    """The keyframe's joint angles with the configured overrides applied."""
    return apply_overrides(
        keyframe, control.standing_posture, robot.joint_names, lambda rule: rule.value
    )


def _pd(rules: tuple[JointGainRule, ...], robot: RobotDescription, what: str) -> JointPDController:
    names = robot.joint_names
    return JointPDController(
        kp=resolve_joint_values(rules, names, lambda r: r.kp, what),
        kd=resolve_joint_values(rules, names, lambda r: r.kd, what),
        position_lower=robot.position_lower,
        position_upper=robot.position_upper,
        torque_limits=robot.torque_limits,
    )


def build_controller(
    mode: str,
    *,
    control: ControlConfig,
    robot_config: RobotConfig,
    robot: RobotDescription,
    keyframe: FloatArray,
    gravity: float,
) -> Controller:
    posture = standing_posture(control, robot, keyframe)
    if mode == "passive":
        return PassiveController(control, robot.num_joints, gravity)
    if mode == "posture":
        pd = _pd(control.posture_gains, robot, "control.posture_gains")
        return PostureController(control, pd, posture, gravity)
    if mode == "balance":
        ankles = tuple(
            AnkleJoints(
                robot.joint_index(foot.ankle_pitch_joint), robot.joint_index(foot.ankle_roll_joint)
            )
            for foot in (robot_config.left_foot, robot_config.right_foot)
        )
        balance = StandingBalanceController(
            control.balance, (ankles[0], ankles[1]), robot.num_joints
        )
        pd = _pd(control.balance_gains, robot, "control.balance_gains")
        return BalanceController(control, pd, posture, balance, gravity)
    raise ValueError(f"unknown control mode {mode!r}")
