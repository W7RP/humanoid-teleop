"""A running simulation session, independent of any UI toolkit.

The session owns the simulation, the active controller and the control loop,
and exposes the operations a front end needs: run/pause/reset, controller
mode, external pushes, rendering and a status snapshot.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum

import mujoco
import numpy as np

from humanoid_teleop.app.control_loop import ControlLoop
from humanoid_teleop.app.realtime import RealTimeStepper
from humanoid_teleop.common.config import AppConfig, control_decimation
from humanoid_teleop.common.logging import fields
from humanoid_teleop.common.math import tilt_angle, yaw_angle
from humanoid_teleop.common.types import RobotState
from humanoid_teleop.control.balance import (
    BalanceAssessment,
    BalanceStatus,
    CopCommand,
    RecoveryTracker,
)
from humanoid_teleop.control.controller import Controller, build_controller, standing_posture
from humanoid_teleop.simulation.environment import build_world
from humanoid_teleop.simulation.mujoco_sim import MujocoSimulation
from humanoid_teleop.visualization.cameras import OffscreenRenderer, RgbImage, third_person_camera
from humanoid_teleop.visualization.overlays import add_balance_markers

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
        renderer_factory: Callable[[mujoco.MjModel], OffscreenRenderer] | None = None,
    ) -> None:
        self._config = config
        model = build_world(config.simulation, config.scene, config.viewer)
        self._sim = MujocoSimulation(model, config.simulation, config.robot)
        self._gravity = float(np.linalg.norm(config.simulation.gravity))
        keyframe = self._sim.keyframe_joint_positions
        self._posture = standing_posture(config.control, self._sim.robot, keyframe)
        self._controllers: dict[str, Controller] = {}
        self._loop = ControlLoop(
            self._sim,
            self._controller(config.control.mode),
            control_decimation(config.control.rate_hz, self._sim.timestep),
            observer=lambda _: self._monitor(),
        )
        self._recovery = RecoveryTracker()
        self._stepper = RealTimeStepper(self._sim.timestep, config.viewer.max_steps_per_frame)
        self._camera = third_person_camera(model, config.third_person_camera)
        self._renderer = renderer_factory(model) if renderer_factory else None
        self._running = False
        self._was_fallen = False
        self._last_status: BalanceStatus | None = None
        self._real_time_factor = 0.0
        self.reset()

    @property
    def simulation(self) -> MujocoSimulation:
        return self._sim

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
        self._loop.reset()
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
        """Run ``num_steps`` control + physics steps, regardless of wall time."""
        self._loop.run(num_steps)

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    def render_third_person(self, show_balance: bool = True) -> RgbImage | None:
        if self._renderer is None:
            return None
        output = self._loop.last_output
        if not show_balance or output is None:
            return self._renderer.render(self._sim.data, self._camera)
        return self._renderer.render(
            self._sim.data,
            self._camera,
            lambda scene: add_balance_markers(scene, output.balance, output.cop),
        )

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
        )

    def _controller(self, mode: str) -> Controller:
        if mode not in self._controllers:
            self._controllers[mode] = build_controller(
                mode,
                control=self._config.control,
                robot_config=self._config.robot,
                robot=self._sim.robot,
                keyframe=self._sim.keyframe_joint_positions,
                gravity=self._gravity,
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
