"""The walking controller: from a velocity command to leg joint targets and torques.

Phases::

    STANDING --command--> LOWERING --> STEPPING --stopped, feet together--> SETTLING
       ^                                  ^                                   |
       |                                  +-------- command again -------------+
       +--------------- RAISING <------------- no command after settle_time --+

* LOWERING: the pelvis sinks to the walking height in double support.
* STEPPING: each step is a double-support weight shift then a swing. The
  swing ends when the foot touches down (after ``early_touchdown`` of the
  swing), or runs over by up to ``late_touchdown`` looking for the floor.
  The landed position, not the plan, becomes the foothold.
* SETTLING: double support with the CoP moving to between the feet.
* RAISING: back up to the standing height, then the standing balance
  controller takes over.

Every control step (in all phases but STANDING):

1. COM reference: c' = omega (xi_ref - c), from the DCM plan.
2. Pelvis target = COM reference minus the measured COM-to-pelvis offset
   (the swinging leg moves the COM relative to the pelvis).
3. Capture-point foot placement: the swing foothold moves by
   gain x (predicted DCM at touchdown - planned DCM at touchdown).
4. Leg IK: the stance leg against the desired pelvis (moving the body) and
   its foot's measured yaw, the swing leg against the measured pelvis
   (placing the foot in the world).
5. CoP command p = p_ref + (1 + k/omega)(xi - xi_ref), realized by contact
   wrenches and tau = g(q) - J^T lambda (``wrench.py``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from humanoid_teleop.common.config import LocomotionConfig, RobotConfig
from humanoid_teleop.common.joint_rules import resolve_joint_values
from humanoid_teleop.common.math import FloatArray, quat_to_rotmat
from humanoid_teleop.common.types import LocomotionCommand, RobotDescription, RobotState
from humanoid_teleop.kinematics.robot_model import KinematicModel
from humanoid_teleop.locomotion.footstep_planner import (
    OTHER,
    SIDES,
    Foothold,
    Footstep,
    FootstepPlanner,
    StepVelocity,
    clamp_to_envelope,
    side_sign,
    wrap,
)
from humanoid_teleop.locomotion.leg_kinematics import LegKinematics, yaw_matrix
from humanoid_teleop.locomotion.trajectory_generator import (
    DcmPlan,
    foothold_center,
    plan_dcm,
    swing_foot,
)
from humanoid_teleop.locomotion.wrench import FootWrench, contact_torques, distribute

PLAN_STEPS = 3  # footsteps planned ahead (the last one closes the stance)
REST_TIME = 1.0  # s of resting CoP appended to every plan
_MAX_JOINT_SPEED = 10.0  # rad/s clamp on the IK targets' finite-difference velocity


class WalkingPhase(StrEnum):
    STANDING = "STANDING"
    LOWERING = "LOWERING"
    STEPPING = "STEPPING"
    SETTLING = "SETTLING"
    RAISING = "RAISING"


@dataclass(frozen=True)
class WalkingOutput:
    phase: WalkingPhase
    leg_joints: np.ndarray  # indices the targets below apply to
    positions: FloatArray  # (len(leg_joints),)
    velocities: FloatArray
    kp: FloatArray
    kd: FloatArray
    feedforward: FloatArray  # (num_joints,) contact-consistent gravity and wrench torques
    command: LocomotionCommand  # after the envelope clamp
    clamped: bool
    step_velocity: FloatArray  # (vx, vy, wz) the current steps use
    swing_side: str | None
    feet: dict[str, Foothold]  # committed footholds
    next_step: Footstep | None
    com_reference: FloatArray
    dcm_reference: FloatArray
    cop_reference: FloatArray
    cop_command: FloatArray
    wrenches: dict[str, FootWrench]
    steps_taken: int


class WalkingController:
    def __init__(
        self,
        config: LocomotionConfig,
        robot_config: RobotConfig,
        robot: RobotDescription,
        kinematics: KinematicModel,
        standing: FloatArray,
        *,
        gravity: float,
        control_period: float,
    ) -> None:
        self._c = config
        self._robot = robot
        self._kin = kinematics
        self._standing = np.asarray(standing, dtype=np.float64)
        self._g = gravity
        self._dt = control_period
        bodies = {"left": robot_config.left_foot.body, "right": robot_config.right_foot.body}
        self._foot_body = {side: kinematics.body_id(body) for side, body in bodies.items()}
        self._legs = LegKinematics(
            kinematics, standing, bodies, config.ik_iterations, config.ik_damping
        )
        self._leg_joints = np.concatenate([self._legs.joints[s] for s in SIDES])
        names = [robot.joint_names[i] for i in self._leg_joints]
        self._kp = resolve_joint_values(config.leg_gains, names, lambda r: r.kp, "leg_gains")
        self._kd = resolve_joint_values(config.leg_gains, names, lambda r: r.kd, "leg_gains")
        self._ankles = {
            side: [
                int(np.flatnonzero(self._leg_joints == robot.joint_index(f"{side}_{p}_joint"))[0])
                for p in ("ankle_pitch", "ankle_roll")
            ]
            for side in SIDES
        }
        self._hip_pitch = {
            side: int(
                np.flatnonzero(self._leg_joints == robot.joint_index(f"{side}_hip_pitch_joint"))[0]
            )
            for side in SIDES
        }
        self._velocity = StepVelocity(config.step_velocity_change)
        self._planner: FootstepPlanner | None = None
        self.reset()

    # ----- public -------------------------------------------------------------------------

    @property
    def phase(self) -> WalkingPhase:
        return self._phase

    @property
    def upper_speed_cap(self) -> float:
        return self._c.upper_speed_cap

    @property
    def upper_smoothing(self) -> float:
        return self._c.upper_smoothing

    @property
    def active(self) -> bool:
        return self._phase is not WalkingPhase.STANDING

    def reset(self) -> None:
        self._phase = WalkingPhase.STANDING
        self._velocity.reset()
        self._steps: list[Footstep] = []
        self._plan: DcmPlan | None = None
        self._previous_q: FloatArray | None = None
        self._steps_taken = 0

    def update(self, state: RobotState, command: LocomotionCommand | None) -> WalkingOutput | None:
        """Leg targets and torques for this control step, or None while just standing."""
        if not self._c.enabled:
            return None
        requested = command or LocomotionCommand.stand()
        clamped = clamp_to_envelope(requested, self._c.envelope)
        moving = _magnitude(clamped) > self._c.start_threshold
        if self._phase is WalkingPhase.STANDING:
            if not moving:
                return None
            self._start(state)
        self._advance_phase(state, clamped, moving)
        if self._phase is WalkingPhase.STANDING:
            return None
        return self._control(state, clamped, clamped != requested)

    # ----- phases -------------------------------------------------------------------------

    def _start(self, state: RobotState) -> None:
        c = self._c
        self._feet = {f.name: Foothold(f.position.copy(), f.yaw) for f in state.feet}
        self._ankle_height = float(np.mean([f.position[2] for f in state.feet]))
        self._planner = FootstepPlanner(c, self._ankle_height)
        self._heading = float(
            self._feet["left"].yaw + wrap(self._feet["right"].yaw - self._feet["left"].yaw) / 2
        )
        self._stance = "right"  # the left foot steps first
        self._com_ref = state.center_of_mass[:2].copy()
        self._com_offset = state.center_of_mass[:2] - state.base_position[:2]
        self._stand_height = float(state.base_position[2])
        pelvis_drop = self._stand_height - c.walk_height
        self._omega = math.sqrt(self._g / (float(state.center_of_mass[2]) - pelvis_drop))
        self._legs.reset(state.joint_positions)
        self._phase_start = state.time
        self._phase = WalkingPhase.LOWERING
        self._velocity.reset()
        self._steps_taken = 0

    def _advance_phase(self, state: RobotState, command: LocomotionCommand, moving: bool) -> None:
        c = self._c
        elapsed = state.time - self._phase_start
        if self._phase is WalkingPhase.LOWERING and elapsed >= c.lower_time:
            self._begin_steps(state, self._feet_midpoint(), command)
        elif self._phase is WalkingPhase.STEPPING:
            self._check_touchdown(state, command)
        elif self._phase is WalkingPhase.SETTLING:
            if moving:
                self._begin_steps(state, self._cop_now(), command)
            elif elapsed >= c.double_support + c.settle_time:
                self._phase, self._phase_start = WalkingPhase.RAISING, state.time
        elif self._phase is WalkingPhase.RAISING and elapsed >= c.raise_time:
            self._phase = WalkingPhase.STANDING
            self._previous_q = None

    def _begin_steps(
        self, state: RobotState, start_cop: FloatArray, command: LocomotionCommand
    ) -> None:
        velocity = self._velocity.advance(command)
        self._replan(start_cop, velocity)
        self._phase, self._phase_start = WalkingPhase.STEPPING, state.time

    def _replan(self, start_cop: FloatArray, velocity: FloatArray) -> None:
        assert self._planner is not None
        self._steps = self._planner.plan(
            self._stance, self._feet[self._stance], velocity, self._heading, PLAN_STEPS
        )
        self._plan = self._dcm_plan(self._steps, start_cop)
        self._base_target = self._steps[0].target.position.copy()

    def _dcm_plan(self, steps: list[Footstep], start_cop: FloatArray) -> DcmPlan:
        c = self._c
        return plan_dcm(
            self._feet,
            self._stance,
            steps,
            start_cop,
            dt=self._dt,
            omega=self._omega,
            double_support=c.double_support,
            single_support=c.single_support,
            forward_offset=c.cop_forward_offset,
            rest_time=REST_TIME,
        )

    def _check_touchdown(self, state: RobotState, command: LocomotionCommand) -> None:
        c = self._c
        local = state.time - self._phase_start
        swing = self._steps[0].side
        progress = (local - c.double_support) / c.single_support
        contact = {f.name: f.in_contact for f in state.feet}
        overrun = progress > 1.0 + c.late_touchdown / c.single_support
        landed = local >= c.double_support and (
            (progress > c.early_touchdown and contact[swing]) or overrun
        )
        if not landed:
            return
        foot = {f.name: f for f in state.feet}[swing]
        planned = self._steps[0].target
        previous_cop = self._cop_center(self._feet[self._stance])
        self._feet[swing] = Foothold(
            np.array([foot.position[0], foot.position[1], self._ankle_height]),
            planned.yaw + wrap(foot.yaw - planned.yaw),
        )
        self._stance, self._heading = swing, planned.yaw
        self._steps_taken += 1
        velocity = self._velocity.advance(command)
        self._phase_start = state.time
        if self._velocity.is_zero and self._feet_together():
            self._steps = []
            self._plan = self._dcm_plan([], previous_cop)
            self._phase = WalkingPhase.SETTLING
        else:
            self._replan(previous_cop, velocity)

    # ----- control ------------------------------------------------------------------------

    def _control(
        self, state: RobotState, command: LocomotionCommand, clamped: bool
    ) -> WalkingOutput:
        c = self._c
        local = state.time - self._phase_start
        com = state.center_of_mass[:2]
        dcm = com + state.center_of_mass_velocity[:2] / self._omega
        height, cop_ref, dcm_ref, swing, targets = self._references(local, dcm)
        positions, kp, kd = self._leg_targets(state, height, swing, targets)

        velocities = (
            np.zeros_like(positions)
            if self._previous_q is None
            else np.clip(
                (positions - self._previous_q) / self._dt, -_MAX_JOINT_SPEED, _MAX_JOINT_SPEED
            )
        )
        self._previous_q = positions.copy()

        cop_command = cop_ref + (1.0 + c.dcm_gain / self._omega) * (dcm - dcm_ref)
        acceleration = self._omega**2 * (com - cop_command)
        force = self._robot.total_mass * np.array([acceleration[0], acceleration[1], self._g])
        support = [f for f in state.feet if f.in_contact and f.name != swing]
        wrenches = distribute(
            cop_command,
            support,
            force,
            center_offset=np.array([c.cop_forward_offset, 0.0]),
            margin=c.cop_margin,
            sole_depth=c.sole_depth,
        )
        feedforward = contact_torques(
            self._kin, state.joint_positions, state.base_orientation, wrenches, self._foot_body
        )
        return WalkingOutput(
            phase=self._phase,
            leg_joints=self._leg_joints,
            positions=positions,
            velocities=velocities,
            kp=kp,
            kd=kd,
            feedforward=feedforward,
            command=command,
            clamped=clamped,
            step_velocity=self._velocity.value.copy(),
            swing_side=swing,
            feet=dict(self._feet),
            next_step=self._steps[0] if self._steps else None,
            com_reference=self._com_ref.copy(),
            dcm_reference=dcm_ref.copy(),
            cop_reference=cop_ref.copy(),
            cop_command=cop_command,
            wrenches=wrenches,
            steps_taken=self._steps_taken,
        )

    def _references(
        self, local: float, dcm: FloatArray
    ) -> tuple[float, FloatArray, FloatArray, str | None, dict[str, Foothold]]:
        """Pelvis height, CoP and DCM references, the swing side and each foot's target."""
        c = self._c
        height = c.walk_height
        swing: str | None = None
        targets = dict(self._feet)
        if self._phase is WalkingPhase.LOWERING:
            blend = 0.5 - 0.5 * math.cos(math.pi * min(1.0, local / c.lower_time))
            height = self._stand_height + (c.walk_height - self._stand_height) * blend
            cop_ref = dcm_ref = self._com_ref
        elif self._phase is WalkingPhase.RAISING:
            blend = 0.5 - 0.5 * math.cos(math.pi * min(1.0, local / c.raise_time))
            height = c.walk_height + (self._stand_height - c.walk_height) * blend
            cop_ref = dcm_ref = self._com_ref
        else:
            assert self._plan is not None
            cop_ref, dcm_ref = self._plan.at(round(local / self._dt))
            self._com_ref = self._com_ref + self._omega * (dcm_ref - self._com_ref) * self._dt
            if self._phase is WalkingPhase.STEPPING and local >= c.double_support:
                swing = self._steps[0].side
                progress = (local - c.double_support) / c.single_support
                if progress < c.adjustment_freeze:
                    self._adjust_foothold(swing, dcm, local)
                targets[swing] = swing_foot(
                    self._feet[swing], self._steps[0].target, progress, c.swing_height, c.swing_sink
                )

        return height, np.asarray(cop_ref, float), np.asarray(dcm_ref, float), swing, targets

    def _leg_targets(
        self, state: RobotState, height: float, swing: str | None, targets: dict[str, Foothold]
    ) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Leg joint positions from IK, and the gains, with stance-leg torso feedback."""
        c = self._c
        measured_offset = state.center_of_mass[:2] - state.base_position[:2]
        alpha = 1.0 - math.exp(-self._dt / c.com_offset_time_constant)
        self._com_offset = self._com_offset + alpha * (measured_offset - self._com_offset)
        pelvis = np.array([*(self._com_ref - self._com_offset), height])
        # Stance feet at their measured yaw: a foot that slipped would otherwise
        # leave the pelvis behind by the slip, and the swing hip, twisting to
        # make up for it, would load the stance foot into slipping further.
        targets = dict(targets)
        for foot in state.feet:
            if foot.name != swing and foot.in_contact:
                planned = targets[foot.name]
                targets[foot.name] = Foothold(
                    planned.position, planned.yaw + wrap(foot.yaw - planned.yaw)
                )
        left, right = targets["left"].yaw, targets["right"].yaw
        pelvis_rotation = yaw_matrix(left + wrap(right - left) / 2.0)
        measured_rotation = quat_to_rotmat(state.base_orientation)

        positions = np.empty(len(self._leg_joints))
        for side in SIDES:
            target = targets[side]
            if side == swing:
                # The swing foot is placed relative to where the pelvis really is.
                q = self._legs.solve(
                    side, state.base_position, measured_rotation, target.position, target.yaw
                )
            else:
                q = self._legs.solve(side, pelvis, pelvis_rotation, target.position, target.yaw)
            positions[self._slice(side)] = q

        pitch = math.atan2(-measured_rotation[2, 0], measured_rotation[2, 2])
        kp, kd = self._kp.copy(), self._kd.copy()
        for foot in state.feet:
            if foot.in_contact and foot.name != swing:
                positions[self._hip_pitch[foot.name]] += c.torso_pitch_gain * pitch
                kp[self._ankles[foot.name]] = c.stance_ankle_kp
                kd[self._ankles[foot.name]] = c.stance_ankle_kd
        return positions, kp, kd

    def _adjust_foothold(self, swing: str, dcm: FloatArray, local: float) -> None:
        """Capture-point placement: shift the foothold by the DCM error predicted at touchdown."""
        c = self._c
        assert self._plan is not None
        stance = self._feet[self._stance]
        stance_cop = self._cop_center(stance)
        remaining = max(0.0, c.double_support + c.single_support - local)
        predicted = stance_cop + (dcm - stance_cop) * math.exp(self._omega * remaining)
        touchdown = round((c.double_support + c.single_support) / self._dt) - 1
        planned = self._plan.at(touchdown)[1]
        shift = np.clip(
            c.foot_placement_gain * (predicted - planned), -c.max_adjustment, c.max_adjustment
        )
        target_yaw = self._steps[0].target.yaw
        position = self._base_target.copy()
        position[:2] += shift
        # Never closer to the stance foot than min_step_width, measured sideways.
        relative = yaw_matrix(-target_yaw) @ (position - stance.position)
        sign = side_sign(swing)
        relative[1] = sign * max(sign * relative[1], c.min_step_width)
        position = stance.position + yaw_matrix(target_yaw) @ relative
        position[2] = self._ankle_height
        self._steps[0] = Footstep(swing, Foothold(position, target_yaw))

    # ----- helpers ------------------------------------------------------------------------

    def _slice(self, side: str) -> slice:
        return slice(0, 6) if side == "left" else slice(6, 12)

    def _cop_center(self, foot: Foothold) -> FloatArray:
        return foothold_center(foot, self._c.cop_forward_offset)

    def _feet_midpoint(self) -> FloatArray:
        return np.asarray(
            (self._cop_center(self._feet["left"]) + self._cop_center(self._feet["right"])) / 2.0
        )

    def _cop_now(self) -> FloatArray:
        assert self._plan is not None
        return np.array(self._plan.cop[-1], dtype=np.float64)

    def _feet_together(self) -> bool:
        """The swing foot already sits where a closing step would put it."""
        assert self._planner is not None
        closing = self._planner.plan(
            self._stance, self._feet[self._stance], np.zeros(3), self._heading, 1
        )[0]
        other = self._feet[OTHER[self._stance]]
        offset = float(np.linalg.norm(closing.target.position[:2] - other.position[:2]))
        return offset < self._c.stop_tolerance and abs(wrap(closing.target.yaw - other.yaw)) < 0.05


def _magnitude(command: LocomotionCommand) -> float:
    return float(
        np.linalg.norm([command.forward_velocity, command.lateral_velocity, command.yaw_rate])
    )
