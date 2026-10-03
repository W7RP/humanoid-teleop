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

``posture`` and ``balance`` also accept a ``TeleopCommand``: joint targets for
the waist and arms plus a crouch depth (teleoperation). The desired posture is
rate-limited into the joint references and the driven joints get
gravity-compensation feedforward if enabled. The legs only ever follow the
stance (standing to crouched); balance stays with the balance controller.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from humanoid_teleop.common.config import (
    ControlConfig,
    JointGainRule,
    RetargetingConfig,
    RobotConfig,
)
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
from humanoid_teleop.control.targets import (
    GravityCompensation,
    Stance,
    TargetShaper,
    TeleopCommand,
    desired_posture,
)
from humanoid_teleop.kinematics.robot_model import KinematicModel


@dataclass(frozen=True)
class ControlOutput:
    torques: FloatArray
    balance: BalanceAssessment
    cop: CopCommand | None  # only the balance controller commands a CoP


class Controller(Protocol):
    @property
    def mode(self) -> str: ...

    def compute(self, state: RobotState, command: TeleopCommand | None = None) -> ControlOutput: ...

    def reset(self) -> None: ...


class PostureReference:
    """Joint references and feedforward from the stance and the teleop command."""

    def __init__(
        self,
        shaper: TargetShaper,
        stance: Stance,
        driven: np.ndarray,
        gravity: GravityCompensation | None,
    ) -> None:
        self._shaper = shaper
        self._stance = stance
        self._driven = driven
        self._gravity = gravity

    def reset(self) -> None:
        self._shaper.reset()

    def targets(self, state: RobotState, command: TeleopCommand | None) -> JointTargets:
        desired = desired_posture(command, self._stance, self._driven)
        positions = self._shaper.update(desired, state.time)
        feedforward = (
            self._gravity.torques(state) if self._gravity is not None else np.zeros_like(positions)
        )
        # The reference's own velocity goes to the D term, so a moving target is
        # followed rather than chased (the PD would otherwise damp toward zero speed).
        return JointTargets(positions, self._shaper.velocity, feedforward)


class PassiveController:
    mode = "passive"

    def __init__(self, control: ControlConfig, num_joints: int, gravity: float) -> None:
        self._control = control
        self._zero = np.zeros(num_joints)
        self._gravity = gravity

    def compute(self, state: RobotState, command: TeleopCommand | None = None) -> ControlOutput:
        balance = assess_balance(state, self._control.balance, self._gravity)
        return ControlOutput(self._zero.copy(), balance, None)

    def reset(self) -> None:
        pass


class PostureController:
    mode = "posture"

    def __init__(
        self, control: ControlConfig, pd: JointPDController, upper: PostureReference, gravity: float
    ) -> None:
        self._control = control
        self._pd = pd
        self._upper = upper
        self._gravity = gravity

    def compute(self, state: RobotState, command: TeleopCommand | None = None) -> ControlOutput:
        balance = assess_balance(state, self._control.balance, self._gravity)
        targets = self._upper.targets(state, command)
        torques = self._pd.torques(targets, state.joint_positions, state.joint_velocities)
        return ControlOutput(torques, balance, None)

    def reset(self) -> None:
        self._upper.reset()


class BalanceController:
    mode = "balance"

    def __init__(
        self,
        control: ControlConfig,
        pd: JointPDController,
        upper: PostureReference,
        balance: StandingBalanceController,
        gravity: float,
    ) -> None:
        self._control = control
        self._pd = pd
        self._upper = upper
        self._balance = balance
        self._gravity = gravity

    def compute(self, state: RobotState, command: TeleopCommand | None = None) -> ControlOutput:
        assessment = assess_balance(state, self._control.balance, self._gravity)
        cop = self._balance.command(state, assessment)
        upper = self._upper.targets(state, command)
        targets = JointTargets(
            upper.positions, upper.velocities, upper.feedforward + cop.ankle_torques
        )
        torques = self._pd.torques(targets, state.joint_positions, state.joint_velocities)
        return ControlOutput(torques, assessment, cop)

    def reset(self) -> None:
        self._upper.reset()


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


def crouched_posture(
    control: ControlConfig, robot: RobotDescription, keyframe: FloatArray
) -> FloatArray:
    """The standing posture with the crouch overrides applied."""
    return apply_overrides(
        standing_posture(control, robot, keyframe),
        control.crouch_posture,
        robot.joint_names,
        lambda rule: rule.value,
    )


def driven_joints(retargeting: RetargetingConfig, robot: RobotDescription) -> np.ndarray:
    """Boolean mask of the joints an upper-body command may drive."""
    return np.array(
        [any(part in name for part in retargeting.upper_body_joints) for name in robot.joint_names]
    )


def build_controller(
    mode: str,
    *,
    control: ControlConfig,
    robot_config: RobotConfig,
    retargeting: RetargetingConfig,
    robot: RobotDescription,
    keyframe: FloatArray,
    gravity: float,
    kinematics: KinematicModel | None = None,
) -> Controller:
    """``kinematics`` (its own instance) enables gravity compensation if configured."""
    stance = Stance(
        standing_posture(control, robot, keyframe), crouched_posture(control, robot, keyframe)
    )
    driven = driven_joints(retargeting, robot)
    compensation = (
        GravityCompensation(kinematics, driven)
        if kinematics is not None and retargeting.gravity_compensation
        else None
    )
    max_velocity = np.where(
        stance.crouch_joints, control.crouch_max_velocity, retargeting.target_max_velocity
    )
    upper = PostureReference(
        TargetShaper(stance.standing, max_velocity), stance, driven, compensation
    )
    if mode == "passive":
        return PassiveController(control, robot.num_joints, gravity)
    if mode == "posture":
        pd = _pd(control.posture_gains, robot, "control.posture_gains")
        return PostureController(control, pd, upper, gravity)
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
        return BalanceController(control, pd, upper, balance, gravity)
    raise ValueError(f"unknown control mode {mode!r}")
