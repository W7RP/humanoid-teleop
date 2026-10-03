"""Data types shared between layers.

These are plain data: the simulation produces them, controllers, estimators
and the UI consume them. Keeping them here lets ``control`` depend on the
robot's description and state without importing the simulation layer.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from humanoid_teleop.common.math import FloatArray


@dataclass(frozen=True)
class JointInfo:
    """One actuated hinge joint and where its data lives in MuJoCo arrays."""

    name: str
    qpos_index: int
    dof_index: int
    actuator_index: int
    position_range: tuple[float, float]
    torque_limit: float


@dataclass(frozen=True)
class RobotDescription:
    """Static facts about the compiled robot, independent of simulation state."""

    base_body: str
    base_body_id: int
    joints: tuple[JointInfo, ...]
    total_mass: float

    @property
    def num_joints(self) -> int:
        return len(self.joints)

    @property
    def joint_names(self) -> tuple[str, ...]:
        return tuple(j.name for j in self.joints)

    @property
    def qpos_indices(self) -> np.ndarray:
        return np.array([j.qpos_index for j in self.joints])

    @property
    def dof_indices(self) -> np.ndarray:
        return np.array([j.dof_index for j in self.joints])

    @property
    def actuator_indices(self) -> np.ndarray:
        return np.array([j.actuator_index for j in self.joints])

    @property
    def torque_limits(self) -> FloatArray:
        return np.array([j.torque_limit for j in self.joints])

    @property
    def position_lower(self) -> FloatArray:
        return np.array([j.position_range[0] for j in self.joints])

    @property
    def position_upper(self) -> FloatArray:
        return np.array([j.position_range[1] for j in self.joints])

    def joint_index(self, name: str) -> int:
        for i, joint in enumerate(self.joints):
            if joint.name == name:
                return i
        raise KeyError(f"no actuated joint named {name!r}")


class GaitMode(StrEnum):
    STAND = "STAND"
    WALK = "WALK"
    RUN = "RUN"


@dataclass(frozen=True)
class LocomotionCommand:
    """What the operator asks the robot's legs to do (consumed by locomotion).

    Velocities are in the robot's heading frame: forward, to the left, and
    counter-clockwise yaw.
    """

    forward_velocity: float  # m/s
    lateral_velocity: float  # m/s
    yaw_rate: float  # rad/s
    gait: GaitMode

    @classmethod
    def stand(cls) -> LocomotionCommand:
        return cls(0.0, 0.0, 0.0, GaitMode.STAND)


@dataclass(frozen=True)
class FootState:
    """Ground-truth contact state of one foot (world frame)."""

    name: str
    position: FloatArray  # origin of the foot body (the ankle)
    yaw: float  # heading of the foot about world z (rad)
    contact_points: FloatArray  # (N, 3): lowest points of the foot's contact geoms
    in_contact: bool
    normal_force: float  # N, summed over the foot's floor contacts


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
    joint_torque_commands: FloatArray  # requested by the controller (N m)
    joint_torques: FloatArray  # actually applied, after actuator limits (N m)
    center_of_mass: FloatArray
    center_of_mass_velocity: FloatArray
    ground_reaction_force: FloatArray  # net force of the floor on the robot, world frame (N)
    feet: tuple[FootState, FootState]  # (left, right)
