"""A running simulation session, independent of any UI toolkit.

Milestone 1 has no controller: the robot is passive (zero joint torque) and
collapses under gravity. Later milestones insert the control stack between
``tick`` and the simulation without changing the front end.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable
from dataclasses import dataclass

import mujoco
import numpy as np

from humanoid_teleop.app.realtime import RealTimeStepper
from humanoid_teleop.common.config import AppConfig
from humanoid_teleop.common.logging import fields
from humanoid_teleop.common.math import tilt_angle
from humanoid_teleop.simulation.environment import build_world
from humanoid_teleop.simulation.mujoco_sim import MujocoSimulation, RobotState
from humanoid_teleop.visualization.cameras import OffscreenRenderer, RgbImage, third_person_camera

log = logging.getLogger(__name__)

# Smoothing factor for the displayed real-time factor (per frame).
_RTF_SMOOTHING = 0.1


@dataclass(frozen=True)
class SessionStatus:
    running: bool
    sim_time: float
    base_height: float
    base_tilt_deg: float
    fallen: bool
    ground_force_n: float
    real_time_factor: float


class SimulationSession:
    def __init__(
        self,
        config: AppConfig,
        renderer_factory: Callable[[mujoco.MjModel], OffscreenRenderer] | None = None,
    ) -> None:
        self._config = config
        model = build_world(config.simulation, config.scene, config.viewer)
        self._sim = MujocoSimulation(model, config.simulation)
        self._zero_torque = np.zeros(self._sim.robot.num_joints)
        self._stepper = RealTimeStepper(self._sim.timestep, config.viewer.max_steps_per_frame)
        self._camera = third_person_camera(model, config.third_person_camera)
        self._renderer = renderer_factory(model) if renderer_factory else None
        self._running = False
        self._was_fallen = False
        self._real_time_factor = 0.0

    @property
    def simulation(self) -> MujocoSimulation:
        return self._sim

    @property
    def running(self) -> bool:
        return self._running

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
        self._sim.reset()
        self._stepper.reset()
        self._was_fallen = False
        log.info("session reset")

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
        for _ in range(num_steps):
            self._sim.set_joint_torques(self._zero_torque)
            self._sim.step()
        fallen = self._sim.is_fallen()
        if fallen and not self._was_fallen:
            log.warning("robot fell", extra=fields(sim_time=self._sim.time))
        self._was_fallen = fallen

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    def render_third_person(self) -> RgbImage | None:
        if self._renderer is None:
            return None
        return self._renderer.render(self._sim.data, self._camera)

    def status(self) -> SessionStatus:
        state: RobotState = self._sim.state()
        return SessionStatus(
            running=self._running,
            sim_time=state.time,
            base_height=float(state.base_position[2]),
            base_tilt_deg=math.degrees(tilt_angle(state.base_orientation)),
            fallen=self._sim.is_fallen(),
            ground_force_n=float(state.ground_reaction_force[2]),
            real_time_factor=self._real_time_factor,
        )
