"""The physics simulation: MuJoCo owns the physical state; this class owns MuJoCo.

Callers command joint torques and advance time. They never write poses
directly, except through the explicit initialization operations ``reset`` and
``place_base``, which are meant for setting up an experiment, not for control.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import mujoco
import numpy as np

from humanoid_teleop.common.config import SimulationConfig
from humanoid_teleop.common.errors import ModelError
from humanoid_teleop.common.logging import fields
from humanoid_teleop.common.math import FloatArray, quat_normalize, tilt_angle
from humanoid_teleop.simulation.environment import FLOOR_GEOM
from humanoid_teleop.simulation.robot import RobotDescription

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class RobotState:
    """Ground-truth robot state read from the physics engine.

    Base linear velocity is in the world frame; base angular velocity is in the
    base body frame (MuJoCo's free-joint convention, and what an IMU measures).
    """

    time: float
    base_position: FloatArray
    base_orientation: FloatArray  # (w, x, y, z)
    base_linear_velocity: FloatArray
    base_angular_velocity: FloatArray
    joint_positions: FloatArray
    joint_velocities: FloatArray
    joint_torques: FloatArray  # torque actually applied by the actuators (N m)
    center_of_mass: FloatArray
    ground_reaction_force: FloatArray  # net force of the floor on the robot, world frame (N)


class MujocoSimulation:
    def __init__(self, model: mujoco.MjModel, config: SimulationConfig) -> None:
        self._model = model
        self._data = mujoco.MjData(model)
        self._config = config
        self._robot = RobotDescription.from_model(model)
        self._keyframe_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_KEY, config.initial_keyframe
        )
        if self._keyframe_id < 0:
            raise ModelError(f"model has no keyframe named {config.initial_keyframe!r}")
        self._floor_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, FLOOR_GEOM)
        if self._floor_geom_id < 0:
            raise ModelError(f"model has no floor geom named {FLOOR_GEOM!r}")
        base_qpos = model.jnt_qposadr[model.body_jntadr[self._robot.base_body_id]]
        base_dof = model.jnt_dofadr[model.body_jntadr[self._robot.base_body_id]]
        self._base_qpos = slice(int(base_qpos), int(base_qpos) + 7)
        self._base_dof = slice(int(base_dof), int(base_dof) + 6)
        # After mj_step, positions and velocities are integrated but derived
        # quantities (COM, contacts, forces) still describe the previous step.
        self._derived_stale = False
        self.reset()
        log.info(
            "simulation ready",
            extra=fields(
                joints=self._robot.num_joints,
                mass_kg=self._robot.total_mass,
                timestep=model.opt.timestep,
                keyframe=config.initial_keyframe,
            ),
        )

    @property
    def model(self) -> mujoco.MjModel:
        return self._model

    @property
    def data(self) -> mujoco.MjData:
        """Raw engine data, for rendering. Control code should use ``state()``."""
        return self._data

    @property
    def robot(self) -> RobotDescription:
        return self._robot

    @property
    def time(self) -> float:
        return float(self._data.time)

    @property
    def timestep(self) -> float:
        return float(self._model.opt.timestep)

    def reset(self) -> None:
        """Restore the configured keyframe pose with zero velocity and zero torque."""
        mujoco.mj_resetDataKeyframe(self._model, self._data, self._keyframe_id)
        mujoco.mj_forward(self._model, self._data)
        self._derived_stale = False

    def place_base(self, position: FloatArray, orientation: FloatArray | None = None) -> None:
        """Initialization only: move the floating base and zero all velocities."""
        self._data.qpos[self._base_qpos][:3] = position
        if orientation is not None:
            self._data.qpos[self._base_qpos][3:] = quat_normalize(orientation)
        self._data.qvel[:] = 0.0
        mujoco.mj_forward(self._model, self._data)
        self._derived_stale = False

    def set_joint_torques(self, torques: FloatArray) -> FloatArray:
        """Command joint torques (N m, joint order of ``robot``); returns the clamped command."""
        command = np.asarray(torques, dtype=np.float64)
        if command.shape != (self._robot.num_joints,):
            raise ValueError(
                f"expected {self._robot.num_joints} torques, got shape {command.shape}"
            )
        if not np.all(np.isfinite(command)):
            raise ValueError("torque command contains non-finite values")
        limits = self._robot.torque_limits
        clamped = np.clip(command, -limits, limits)
        self._data.ctrl[self._robot.actuator_indices] = clamped
        self._derived_stale = True
        return clamped

    def step(self, num_steps: int = 1) -> None:
        for _ in range(num_steps):
            mujoco.mj_step(self._model, self._data)
        self._derived_stale = self._derived_stale or num_steps > 0

    def state(self) -> RobotState:
        """Snapshot with every quantity evaluated at the current time."""
        if self._derived_stale:
            # Recomputes derived quantities only; it does not advance or alter
            # the trajectory (mj_step recomputes all of this itself).
            mujoco.mj_forward(self._model, self._data)
            self._derived_stale = False
        data = self._data
        base_qpos = data.qpos[self._base_qpos]
        base_qvel = data.qvel[self._base_dof]
        return RobotState(
            time=float(data.time),
            base_position=base_qpos[:3].copy(),
            base_orientation=base_qpos[3:].copy(),
            base_linear_velocity=base_qvel[:3].copy(),
            base_angular_velocity=base_qvel[3:].copy(),
            joint_positions=data.qpos[self._robot.qpos_indices].copy(),
            joint_velocities=data.qvel[self._robot.dof_indices].copy(),
            joint_torques=data.actuator_force[self._robot.actuator_indices].copy(),
            center_of_mass=data.subtree_com[self._robot.base_body_id].copy(),
            ground_reaction_force=self._ground_reaction_force(),
        )

    def is_fallen(self) -> bool:
        """Ground-truth fall flag: base too low or tilted too far (see config)."""
        base = self._data.qpos[self._base_qpos]
        too_low = float(base[2]) < self._config.fall_height_threshold
        too_tilted = tilt_angle(base[3:]) > math.radians(self._config.fall_tilt_threshold_deg)
        return too_low or too_tilted

    def _ground_reaction_force(self) -> FloatArray:
        total = np.zeros(3)
        wrench = np.zeros(6)
        for i in range(self._data.ncon):
            contact = self._data.contact[i]
            if self._floor_geom_id not in (contact.geom1, contact.geom2):
                continue
            mujoco.mj_contactForce(self._model, self._data, i, wrench)
            # Contact frame rows are (normal, tangent1, tangent2); the force acts
            # on geom2 along +normal, so flip it when the robot is geom1.
            world_force = contact.frame.reshape(3, 3).T @ wrench[:3]
            total += world_force if contact.geom2 != self._floor_geom_id else -world_force
        return total
