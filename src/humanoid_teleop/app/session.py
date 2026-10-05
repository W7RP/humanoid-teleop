"""A running simulation session, independent of any UI toolkit.

The session owns the simulation, the active controller and the control loop,
and exposes the operations a front end needs: run/pause/reset, controller
mode, external pushes, rendering and a status snapshot.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from enum import StrEnum

import mujoco
import numpy as np

from humanoid_teleop.app.control_loop import ControlLoop
from humanoid_teleop.app.perception_pipeline import PerceptionResult
from humanoid_teleop.app.realtime import RealTimeStepper
from humanoid_teleop.app.state_provider import StateProvider
from humanoid_teleop.app.teleop_input import SimClockTeleopInput, TeleopInput
from humanoid_teleop.common.config import (
    AppConfig,
    EnvelopeConfig,
    StateSource,
    control_decimation,
)
from humanoid_teleop.common.logging import fields
from humanoid_teleop.common.math import FloatArray, quat_to_rotmat, tilt_angle, yaw_angle
from humanoid_teleop.common.types import LocomotionCommand, RobotState
from humanoid_teleop.control.balance import (
    BalanceAssessment,
    BalanceStatus,
    CopCommand,
    RecoveryTracker,
)
from humanoid_teleop.control.controller import (
    Controller,
    build_controller,
    crouched_posture,
    standing_posture,
)
from humanoid_teleop.control.targets import Stance, TeleopCommand
from humanoid_teleop.estimation.state_estimator import StateEstimator
from humanoid_teleop.kinematics.robot_model import KinematicModel
from humanoid_teleop.locomotion.gait_controller import WalkingOutput
from humanoid_teleop.motion.intent import Intent, IntentFrame
from humanoid_teleop.retargeting.upper_body import TeleopResult, UpperBodyTeleop
from humanoid_teleop.simulation.environment import HEAD_CAMERA, build_world
from humanoid_teleop.simulation.mujoco_sim import MujocoSimulation
from humanoid_teleop.simulation.sensors import SensorReadings, SensorSuite
from humanoid_teleop.visualization.cameras import (
    OffscreenRenderer,
    RendererFactory,
    RgbImage,
    first_person_camera,
    third_person_camera,
)
from humanoid_teleop.visualization.overlays import (
    add_balance_markers,
    add_pointing_ray,
    add_walking_markers,
)

log = logging.getLogger(__name__)

# Smoothing factor for the displayed real-time factor (per frame).
_RTF_SMOOTHING = 0.1


class PushDirection(StrEnum):
    """Push directions relative to the robot's heading."""

    FORWARD = "forward"
    BACKWARD = "backward"
    LEFT = "left"
    RIGHT = "right"


_DIRECTION_ANGLE = {
    PushDirection.FORWARD: 0.0,
    PushDirection.LEFT: math.pi / 2,
    PushDirection.BACKWARD: math.pi,
    PushDirection.RIGHT: -math.pi / 2,
}


@dataclass(frozen=True)
class TeleopStatus:
    source: str
    enabled: bool
    active: bool  # a recent skeleton is driving the upper body
    perception: PerceptionResult | None  # latest pose (for display)
    result: TeleopResult | None  # latest retargeting/IK result
    hand_errors: dict[str, float]  # goal vs actual robot hand (m), per driven arm
    intent: IntentFrame | None  # what the operator means (None before the first pose)
    # False when the controller cannot walk (fixed base, locomotion disabled):
    # commands are still produced, the robot holds its stance.
    locomotion_available: bool

    @property
    def locomotion(self) -> LocomotionCommand:
        return self.intent.command if self.intent is not None else LocomotionCommand.stand()


@dataclass(frozen=True)
class EstimationStatus:
    """The estimate against ground truth, and what the sensors read."""

    source: StateSource  # what the controllers are given
    noise_scale: float
    readings: SensorReadings
    estimate: RobotState
    truth: RobotState
    gyro_bias: FloatArray  # estimated (rad/s)
    true_gyro_bias: FloatArray  # what the simulated IMU actually adds

    @property
    def tilt_error_deg(self) -> float:
        """Angle between the true and estimated body z axes."""
        true_z = quat_to_rotmat(self.truth.base_orientation)[:, 2]
        estimated_z = quat_to_rotmat(self.estimate.base_orientation)[:, 2]
        return math.degrees(math.acos(float(np.clip(true_z @ estimated_z, -1.0, 1.0))))

    @property
    def heading_error_deg(self) -> float:
        error = yaw_angle(self.estimate.base_orientation) - yaw_angle(self.truth.base_orientation)
        return math.degrees(math.remainder(error, math.tau))

    @property
    def position_error(self) -> FloatArray:
        return np.asarray(self.estimate.base_position - self.truth.base_position)

    @property
    def velocity_error(self) -> float:
        error = self.estimate.center_of_mass_velocity - self.truth.center_of_mass_velocity
        return float(np.linalg.norm(error))

    @property
    def contacts(self) -> tuple[bool, bool]:
        return self.estimate.feet[0].in_contact, self.estimate.feet[1].in_contact

    @property
    def true_contacts(self) -> tuple[bool, bool]:
        return self.truth.feet[0].in_contact, self.truth.feet[1].in_contact


@dataclass(frozen=True)
class SessionStatus:
    running: bool
    mode: str
    sim_time: float
    real_time_factor: float
    state: RobotState
    fallen: bool
    balance: BalanceAssessment | None  # None until the controller has run once
    cop: CopCommand | None
    balance_status: BalanceStatus | None  # FALLEN overrides the controller's view
    last_recovery_time: float | None
    torque_usage: float  # largest applied torque as a fraction of its joint's limit
    teleop: TeleopStatus | None
    drive_source: str  # who commands the legs: "manual", "operator" or "none"
    walking: WalkingOutput | None  # None while the robot stands
    estimation: EstimationStatus | None  # None before the first control step

    @property
    def base_height(self) -> float:
        return float(self.state.base_position[2])

    @property
    def base_tilt_deg(self) -> float:
        return math.degrees(tilt_angle(self.state.base_orientation))

    @property
    def ground_force_n(self) -> float:
        return float(self.state.ground_reaction_force[2])


class SimulationSession:
    def __init__(
        self,
        config: AppConfig,
        renderer_factory: RendererFactory | None = None,
    ) -> None:
        self._config = config
        model = build_world(config.simulation, config.scene, config.viewer, config.head_camera)
        self._sim = MujocoSimulation(model, config.simulation, config.robot)
        self._gravity = float(np.linalg.norm(config.simulation.gravity))
        keyframe = self._sim.keyframe_joint_positions
        self._posture = standing_posture(config.control, self._sim.robot, keyframe)
        self._stance = Stance(
            self._posture, crouched_posture(config.control, self._sim.robot, keyframe)
        )
        self._model = model
        self._controllers: dict[str, Controller] = {}
        self._teleop = UpperBodyTeleop(
            KinematicModel(model, self._sim.robot), config.retargeting, self._posture
        )
        self._teleop_input: TeleopInput | None = None
        self._manual_locomotion: LocomotionCommand | None = None
        self._teleop_enabled = True
        self._teleop_result: TeleopResult | None = None
        self._intent: IntentFrame | None = None
        self._last_primary: Intent | None = None
        self._last_pose_time = -math.inf
        sensors = SensorSuite(self._sim, config.sensors)
        self._provider = StateProvider(
            self._sim,
            sensors,
            StateEstimator(
                config.estimation,
                config.robot,
                KinematicModel(model, self._sim.robot),
                gravity=self._gravity,
                # The estimate's world frame is where the robot starts.
                start_position=self._sim.state().base_position,
                imu_site=sensors.imu_site,
            ),
            config.estimation.state_source,
        )
        self._loop = ControlLoop(
            self._sim,
            self._controller(config.control.mode),
            control_decimation(config.control.rate_hz, self._sim.timestep),
            observer=lambda _: self._monitor(),
            sense=self._provider.sense,
        )
        self._recovery = RecoveryTracker()
        self._stepper = RealTimeStepper(self._sim.timestep, config.viewer.max_steps_per_frame)
        self._camera = third_person_camera(model, config.third_person_camera)
        self._head_camera = first_person_camera(model, HEAD_CAMERA)
        self._renderer_factory = renderer_factory
        viewer = config.viewer
        self._renderer = (
            renderer_factory(model, viewer.width, viewer.height) if renderer_factory else None
        )
        # Created on first use: a second GL context only when the POV is shown.
        self._head_renderer: OffscreenRenderer | None = None
        self._running = False
        self._was_fallen = False
        self._last_status: BalanceStatus | None = None
        self._real_time_factor = 0.0
        self.reset()

    @property
    def simulation(self) -> MujocoSimulation:
        return self._sim

    @property
    def posture(self) -> np.ndarray:
        """The standing posture the robot resets to and rests in."""
        return self._posture.copy()

    @property
    def running(self) -> bool:
        return self._running

    @property
    def mode(self) -> str:
        return self._loop.controller.mode

    @mode.setter
    def mode(self, value: str) -> None:
        self._loop.controller = self._controller(value)
        log.info("controller changed", extra=fields(mode=value, sim_time=self._sim.time))

    @property
    def speed(self) -> float:
        return self._stepper.speed

    @speed.setter
    def speed(self, value: float) -> None:
        self._stepper.speed = value

    def drive(self, command: LocomotionCommand | None) -> None:
        """Manual walking command (keyboard, tests); overrides the operator's. None releases it."""
        self._manual_locomotion = command
        self._update_locomotion()

    @property
    def state_source(self) -> StateSource:
        """What the controllers are given: the sensor-based estimate or ground truth."""
        return self._provider.source

    @state_source.setter
    def state_source(self, value: StateSource) -> None:
        self._provider.source = value
        log.info("state source changed", extra=fields(source=value, sim_time=self._sim.time))

    @property
    def sensor_noise_scale(self) -> float:
        return self._provider.sensors.noise_scale

    @sensor_noise_scale.setter
    def sensor_noise_scale(self, value: float) -> None:
        self._provider.sensors.noise_scale = value

    @property
    def drive_envelope(self) -> EnvelopeConfig:
        """The speeds a manual driver may ask for."""
        return self._config.locomotion.envelope

    @property
    def locomotion_available(self) -> bool:
        return self._config.locomotion.enabled and self.mode == "balance"

    def _update_locomotion(self) -> None:
        if self._manual_locomotion is not None:
            self._loop.locomotion = self._manual_locomotion
        elif self._teleop_enabled and self._loop.command is not None and self._intent is not None:
            self._loop.locomotion = self._intent.command
        else:
            self._loop.locomotion = None

    def attach_teleop(self, teleop_input: TeleopInput) -> None:
        """Drive the upper body from an operator pose source."""
        self.detach_teleop()
        self._teleop_input = teleop_input
        self._teleop.reset()
        log.info("teleoperation attached", extra=fields(source=teleop_input.description))

    def detach_teleop(self) -> None:
        if self._teleop_input is not None:
            self._teleop_input.close()
        self._teleop_input = None
        self._teleop_result = None
        self._loop.command = None

    @property
    def teleop_enabled(self) -> bool:
        return self._teleop_enabled

    @teleop_enabled.setter
    def teleop_enabled(self, enabled: bool) -> None:
        self._teleop_enabled = enabled
        if not enabled:
            self._loop.command = None  # the shaper eases the arms back to posture
        log.info("teleoperation toggled", extra=fields(enabled=enabled))

    def start(self) -> None:
        self._running = True
        self._stepper.reset()
        log.info("session started", extra=fields(sim_time=self._sim.time))

    def pause(self) -> None:
        self._running = False
        self._real_time_factor = 0.0
        log.info("session paused", extra=fields(sim_time=self._sim.time))

    def reset(self) -> None:
        """Put the robot back in the standing posture, feet on the floor, at rest."""
        self._sim.reset(self._posture)
        self._provider.reset()
        self._loop.reset()
        self._teleop.reset()
        self._teleop_result = None
        self._intent = None
        self._manual_locomotion = None
        self._last_primary = None
        self._last_pose_time = -math.inf
        if isinstance(self._teleop_input, SimClockTeleopInput):
            self._teleop_input.restart_clock(self._sim.time)
        self._stepper.reset()
        self._recovery.reset()
        self._was_fallen = False
        self._last_status = None
        log.info("session reset", extra=fields(mode=self.mode))

    def push(self, direction: PushDirection, force: float) -> None:
        """Horizontal push on the configured body, relative to the robot's heading."""
        disturbance = self._config.disturbance
        heading = yaw_angle(self._sim.state().base_orientation)
        angle = heading + _DIRECTION_ANGLE[direction]
        vector = force * np.array([math.cos(angle), math.sin(angle), 0.0])
        self._sim.apply_push(disturbance.body, vector, disturbance.duration)

    def tick(self, wall_elapsed: float) -> None:
        """Advance physics by the sim time corresponding to ``wall_elapsed`` seconds."""
        if not self._running:
            return
        steps = self._stepper.steps_for(wall_elapsed)
        self.advance(steps)
        if wall_elapsed > 0.0:
            instant = steps * self._sim.timestep / wall_elapsed
            self._real_time_factor += _RTF_SMOOTHING * (instant - self._real_time_factor)

    def advance(self, num_steps: int) -> None:
        """Run ``num_steps`` control + physics steps, regardless of wall time.

        With teleoperation attached, new operator poses are taken up at
        their own rate (every control period at most) as simulated time
        passes, so a recorded source plays back in sync with the physics.
        """
        if self._teleop_input is None:
            self._loop.run(num_steps)
            return
        decimation = control_decimation(self._config.control.rate_hz, self._sim.timestep)
        remaining = num_steps
        while remaining > 0:
            self._update_teleop()
            chunk = min(decimation, remaining)
            self._loop.run(chunk)
            remaining -= chunk

    def _update_teleop(self) -> None:
        if self._teleop_input is None:
            return
        now = self._sim.time
        result = self._teleop_input.poll(now)
        if result is not None:
            self._note_intent(result.intent)
        if result is not None and result.skeleton is not None:
            self._last_pose_time = now
            depth = result.intent.crouch_depth
            self._teleop_result = self._teleop.update(result.skeleton, self._stance.posture(depth))
            if self._teleop_enabled:
                self._loop.command = TeleopCommand(
                    self._teleop_result.joint_targets, depth, result.raw.timestamp
                )
        if now - self._last_pose_time > self._config.retargeting.pose_timeout:
            self._loop.command = None
        self._update_locomotion()

    def _note_intent(self, intent: IntentFrame) -> None:
        self._intent = intent
        if intent.primary != self._last_primary:
            log.info(
                "operator intent",
                extra=fields(
                    intent=intent.primary.value,
                    active=",".join(sorted(i.value for i in intent.active)) or "-",
                    sim_time=self._sim.time,
                ),
            )
            self._last_primary = intent.primary

    def close(self) -> None:
        self.detach_teleop()
        for renderer in (self._renderer, self._head_renderer):
            if renderer is not None:
                renderer.close()
        self._renderer = self._head_renderer = None
        self._renderer_factory = None

    def render_third_person(self, show_balance: bool = True) -> RgbImage | None:
        if self._renderer is None:
            return None
        output = self._loop.last_output
        rays = self.pointing_rays()

        def decorate(scene: mujoco.MjvScene) -> None:
            if show_balance and output is not None:
                add_balance_markers(scene, output.balance, output.cop)
                if (walk := output.walking) is not None:
                    target = walk.next_step.target if walk.next_step is not None else None
                    add_walking_markers(scene, walk.feet, target)
            for shoulder, hand in rays:
                add_pointing_ray(scene, shoulder, hand)

        return self._renderer.render(self._sim.data, self._camera, decorate)

    def render_first_person(self, full_size: bool = False) -> RgbImage | None:
        """What the robot's head camera sees: no debug markers, nothing added.

        ``head_camera`` sets the image size; ``full_size`` renders at the
        main viewer's size instead (same vertical field of view).
        """
        if full_size:
            if self._renderer is None:
                return None
            return self._renderer.render(self._sim.data, self._head_camera)
        if self._head_renderer is None:
            if self._renderer_factory is None:
                return None
            head = self._config.head_camera
            self._head_renderer = self._renderer_factory(self._model, head.width, head.height)
        return self._head_renderer.render(self._sim.data, self._head_camera)

    def pointing_rays(self) -> list[tuple[np.ndarray, np.ndarray]]:
        """World (shoulder, hand) of each robot arm whose operator arm is pointing."""
        intent = self._intent
        if intent is None or self._loop.command is None:
            return []
        data, rays = self._sim.data, []
        for side, arm in (
            ("left", self._config.retargeting.left_arm),
            ("right", self._config.retargeting.right_arm),
        ):
            if intent.arms[side].intent is not Intent.POINT:
                continue
            shoulder = data.body(arm.shoulder_body).xpos.copy()
            hand_body = data.body(arm.hand_body)
            hand = hand_body.xpos + hand_body.xmat.reshape(3, 3) @ np.array(arm.hand_offset)
            rays.append((shoulder, hand))
        return rays

    def status(self) -> SessionStatus:
        output = self._loop.last_output
        state = self._sim.state()
        return SessionStatus(
            running=self._running,
            mode=self.mode,
            sim_time=self._sim.time,
            real_time_factor=self._real_time_factor,
            state=state,
            fallen=self._sim.is_fallen(),
            balance=output.balance if output else None,
            cop=output.cop if output else None,
            balance_status=self._balance_status(),
            last_recovery_time=self._recovery.last_recovery_time,
            torque_usage=float(np.max(np.abs(state.joint_torques) / self._sim.robot.torque_limits)),
            teleop=self._teleop_status(state.joint_positions),
            drive_source=self._drive_source(),
            walking=output.walking if output else None,
            estimation=self._estimation_status(),
        )

    def _estimation_status(self) -> EstimationStatus | None:
        provider = self._provider
        if provider.readings is None or provider.estimate is None or provider.truth is None:
            return None
        sensors = provider.sensors
        return EstimationStatus(
            source=provider.source,
            noise_scale=sensors.noise_scale,
            readings=provider.readings,
            estimate=provider.estimate,
            truth=provider.truth,
            gyro_bias=provider.estimator.ekf.gyro_bias.copy(),
            true_gyro_bias=sensors.noise_scale * sensors.gyro_bias,
        )

    def _drive_source(self) -> str:
        if self._loop.locomotion is None:
            return "none"
        return "manual" if self._manual_locomotion is not None else "operator"

    def _teleop_status(self, joint_positions: np.ndarray) -> TeleopStatus | None:
        if self._teleop_input is None:
            return None
        result = self._teleop_result
        active = self._loop.command is not None
        return TeleopStatus(
            source=self._teleop_input.description,
            enabled=self._teleop_enabled,
            active=active,
            perception=self._teleop_input.latest(),
            result=result,
            hand_errors=(
                self._teleop.hand_errors(result, joint_positions)
                if result is not None and active
                else {}
            ),
            intent=self._intent,
            locomotion_available=self.locomotion_available,
        )

    def _controller(self, mode: str) -> Controller:
        if mode not in self._controllers:
            self._controllers[mode] = build_controller(
                mode,
                control=self._config.control,
                robot_config=self._config.robot,
                retargeting=self._config.retargeting,
                robot=self._sim.robot,
                keyframe=self._sim.keyframe_joint_positions,
                gravity=self._gravity,
                kinematics=KinematicModel(self._model, self._sim.robot),
                locomotion=self._config.locomotion,
                walking_kinematics=KinematicModel(self._model, self._sim.robot),
                control_period=1.0 / self._config.control.rate_hz,
            )
        return self._controllers[mode]

    def _balance_status(self) -> BalanceStatus | None:
        if self._sim.is_fallen():
            return BalanceStatus.FALLEN
        output = self._loop.last_output
        return output.balance.status if output else None

    def _monitor(self) -> None:
        """Every control step: log fall and balance-status transitions, time recoveries."""
        fallen = self._sim.is_fallen()
        if fallen and not self._was_fallen:
            log.warning("robot fell", extra=fields(sim_time=self._sim.time, mode=self.mode))
        self._was_fallen = fallen
        status = self._balance_status()
        if status is None:
            return
        self._recovery.update(self._sim.time, status)
        if status != self._last_status:
            log.info(
                "balance status",
                extra=fields(
                    status=status.value,
                    sim_time=self._sim.time,
                    recovery_s=self._recovery.last_recovery_time,
                ),
            )
            self._last_status = status
