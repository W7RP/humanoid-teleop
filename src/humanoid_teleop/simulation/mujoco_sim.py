"""The physics simulation: MuJoCo owns the physical state; this class owns MuJoCo.

Callers command joint torques, apply external pushes and advance time. They
never write poses directly, except through the explicit initialization
operations ``reset`` and ``place_base``, which set up an experiment and are
not meant for control.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import mujoco
import numpy as np

from humanoid_teleop.common.config import RobotConfig, SimulationConfig
from humanoid_teleop.common.errors import ModelError
from humanoid_teleop.common.joint_rules import resolve_joint_values
from humanoid_teleop.common.logging import fields
from humanoid_teleop.common.math import FloatArray, quat_normalize, tilt_angle
from humanoid_teleop.common.types import FootState, RobotDescription, RobotState
from humanoid_teleop.simulation.actuators import MotorModel
from humanoid_teleop.simulation.environment import FLOOR_GEOM
from humanoid_teleop.simulation.robot import describe_robot

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class _Foot:
    name: str
    body_id: int
    sphere_geoms: tuple[int, ...]


@dataclass
class _Push:
    body_id: int
    force: FloatArray
    remaining_steps: int


class MujocoSimulation:
    def __init__(
        self, model: mujoco.MjModel, config: SimulationConfig, robot_config: RobotConfig
    ) -> None:
        self._model = model
        self._data = mujoco.MjData(model)
        self._config = config
        self._robot = describe_robot(model)
        self._motors = MotorModel(
            self._robot.torque_limits,
            resolve_joint_values(
                robot_config.velocity_limits,
                self._robot.joint_names,
                lambda rule: rule.value,
                "robot.velocity_limits",
            ),
            robot_config.torque_speed_knee_fraction,
        )
        self._keyframe_id = self._require_id(mujoco.mjtObj.mjOBJ_KEY, config.initial_keyframe)
        self._floor_geom_id = self._require_id(mujoco.mjtObj.mjOBJ_GEOM, FLOOR_GEOM)
        self._feet = (
            self._find_foot("left", robot_config.left_foot.body),
            self._find_foot("right", robot_config.right_foot.body),
        )
        base_joint = model.body_jntadr[self._robot.base_body_id]
        base_qpos, base_dof = int(model.jnt_qposadr[base_joint]), int(model.jnt_dofadr[base_joint])
        self._base_qpos = slice(base_qpos, base_qpos + 7)
        self._base_dof = slice(base_dof, base_dof + 6)
        self._command = np.zeros(self._robot.num_joints)
        self._pushes: list[_Push] = []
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
    def motors(self) -> MotorModel:
        return self._motors

    @property
    def keyframe_joint_positions(self) -> FloatArray:
        """Joint angles of the configured reset keyframe."""
        qpos = self._model.key_qpos[self._keyframe_id]
        return np.array(qpos[self._robot.qpos_indices])

    @property
    def time(self) -> float:
        return float(self._data.time)

    @property
    def timestep(self) -> float:
        return float(self._model.opt.timestep)

    def reset(self, joint_positions: FloatArray | None = None) -> None:
        """Initialization: restore the keyframe, optionally with other joint angles.

        With ``joint_positions`` the base is lowered or raised so the lowest
        foot contact point rests exactly on the floor. Velocities, torque
        commands and pushes are cleared.
        """
        mujoco.mj_resetDataKeyframe(self._model, self._data, self._keyframe_id)
        if joint_positions is not None:
            if np.shape(joint_positions) != (self._robot.num_joints,):
                raise ValueError(f"expected {self._robot.num_joints} joint positions")
            self._data.qpos[self._robot.qpos_indices] = joint_positions
            mujoco.mj_kinematics(self._model, self._data)
            lowest = min(float(np.min(self._contact_points(foot)[:, 2])) for foot in self._feet)
            self._data.qpos[self._base_qpos.start + 2] -= lowest
        self._command[:] = 0.0
        self._pushes.clear()
        self._data.xfrc_applied[:] = 0.0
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
        """Command joint torques (N m, joint order of ``robot``).

        Returns the command clamped to the static torque limits. The motors
        may deliver less, depending on joint speed (see ``MotorModel``).
        """
        command = np.asarray(torques, dtype=np.float64)
        if command.shape != (self._robot.num_joints,):
            raise ValueError(
                f"expected {self._robot.num_joints} torques, got shape {command.shape}"
            )
        if not np.all(np.isfinite(command)):
            raise ValueError("torque command contains non-finite values")
        limits = self._robot.torque_limits
        self._command = np.clip(command, -limits, limits)
        self._derived_stale = True
        return self._command.copy()

    def apply_push(self, body: str, force: FloatArray, duration: float) -> None:
        """Apply a constant world-frame force at ``body``'s centre of mass for ``duration`` s."""
        body_id = self._require_id(mujoco.mjtObj.mjOBJ_BODY, body)
        steps = round(duration / self.timestep)
        if steps < 1:
            raise ValueError("push duration is shorter than one physics step")
        self._pushes.append(_Push(body_id, np.asarray(force, dtype=np.float64), steps))
        log.info("push applied", extra=fields(body=body, force=list(force), duration=duration))

    def step(self, num_steps: int = 1) -> None:
        robot = self._robot
        for _ in range(num_steps):
            velocity = self._data.qvel[robot.dof_indices]
            self._data.ctrl[robot.actuator_indices] = self._motors.available_torque(
                self._command, velocity
            )
            self._apply_pushes()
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
        mujoco.mj_subtreeVel(self._model, data)
        base_qpos = data.qpos[self._base_qpos]
        base_qvel = data.qvel[self._base_dof]
        ground_force, foot_forces = self._contact_forces()
        return RobotState(
            time=float(data.time),
            base_position=base_qpos[:3].copy(),
            base_orientation=base_qpos[3:].copy(),
            base_linear_velocity=base_qvel[:3].copy(),
            base_angular_velocity=base_qvel[3:].copy(),
            joint_positions=data.qpos[self._robot.qpos_indices].copy(),
            joint_velocities=data.qvel[self._robot.dof_indices].copy(),
            joint_torque_commands=self._command.copy(),
            joint_torques=data.actuator_force[self._robot.actuator_indices].copy(),
            center_of_mass=data.subtree_com[self._robot.base_body_id].copy(),
            center_of_mass_velocity=data.subtree_linvel[self._robot.base_body_id].copy(),
            ground_reaction_force=ground_force,
            feet=(
                self._foot_state(self._feet[0], foot_forces[0]),
                self._foot_state(self._feet[1], foot_forces[1]),
            ),
        )

    def is_fallen(self) -> bool:
        """Ground-truth fall flag: base too low or tilted too far (see config)."""
        base = self._data.qpos[self._base_qpos]
        too_low = float(base[2]) < self._config.fall_height_threshold
        too_tilted = tilt_angle(base[3:]) > math.radians(self._config.fall_tilt_threshold_deg)
        return too_low or too_tilted

    def _apply_pushes(self) -> None:
        self._data.xfrc_applied[:] = 0.0
        for push in self._pushes:
            self._data.xfrc_applied[push.body_id, :3] += push.force
            push.remaining_steps -= 1
        self._pushes = [p for p in self._pushes if p.remaining_steps > 0]

    def _require_id(self, kind: mujoco.mjtObj, name: str) -> int:
        obj_id = int(mujoco.mj_name2id(self._model, kind, name))
        if obj_id < 0:
            raise ModelError(f"model has no {kind.name.removeprefix('mjOBJ_').lower()} {name!r}")
        return obj_id

    def _find_foot(self, name: str, body: str) -> _Foot:
        body_id = self._require_id(mujoco.mjtObj.mjOBJ_BODY, body)
        model = self._model
        colliding = [
            g
            for g in range(model.ngeom)
            if model.geom_bodyid[g] == body_id
            and (model.geom_contype[g] or model.geom_conaffinity[g])
        ]
        if not colliding or any(
            model.geom_type[g] != mujoco.mjtGeom.mjGEOM_SPHERE for g in colliding
        ):
            raise ModelError(f"foot body {body!r} must collide through sphere geoms only")
        return _Foot(name, body_id, tuple(colliding))

    def _contact_points(self, foot: _Foot) -> FloatArray:
        geoms = list(foot.sphere_geoms)
        points = np.array(self._data.geom_xpos[geoms], dtype=np.float64)
        points[:, 2] -= self._model.geom_size[geoms, 0]
        return points

    def _foot_state(self, foot: _Foot, normal_force: float) -> FootState:
        rotation = self._data.xmat[foot.body_id].reshape(3, 3)
        return FootState(
            name=foot.name,
            position=self._data.xpos[foot.body_id].copy(),
            yaw=math.atan2(rotation[1, 0], rotation[0, 0]),
            contact_points=self._contact_points(foot),
            in_contact=normal_force > 0.0,
            normal_force=normal_force,
        )

    def _contact_forces(self) -> tuple[FloatArray, tuple[float, float]]:
        """Net floor force on the robot (world frame) and per-foot normal force."""
        total = np.zeros(3)
        per_foot = [0.0, 0.0]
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
            robot_geom = contact.geom2 if contact.geom1 == self._floor_geom_id else contact.geom1
            for k, foot in enumerate(self._feet):
                if robot_geom in foot.sphere_geoms:
                    per_foot[k] += float(wrench[0])
        return total, (per_foot[0], per_foot[1])
