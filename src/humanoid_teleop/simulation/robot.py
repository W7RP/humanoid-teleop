"""Robot model loading and a typed description of its joints and actuators.

The vendored Unitree G1 MJCF is left unmodified on disk; on load:

* Its MuJoCo ``position`` actuators (a PD loop evaluated inside the physics
  engine) are replaced with direct torque ``motor`` actuators whose control
  range equals the joint's torque limit (``actuatorfrcrange``), so control
  lives in this project's controller layer.
* Joint-limit constraints are made stiffer than MuJoCo's default (see
  ``joint_limit_time_constant`` in the config).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from humanoid_teleop.common.errors import ModelError
from humanoid_teleop.common.math import FloatArray

# Critically damped joint-limit constraint (MuJoCo solref damping ratio).
_LIMIT_DAMPING_RATIO = 1.0


def load_robot_spec(model_path: Path, joint_limit_time_constant: float) -> mujoco.MjSpec:
    """Load the robot MJCF and convert it to direct torque actuation."""
    try:
        spec = mujoco.MjSpec.from_file(str(model_path))
    except ValueError as exc:
        raise ModelError(f"failed to load robot model {model_path}: {exc}") from exc

    free_joints = [j for j in spec.joints if j.type == mujoco.mjtJoint.mjJNT_FREE]
    if len(free_joints) != 1:
        raise ModelError(f"expected exactly one floating base joint, found {len(free_joints)}")

    for actuator in list(spec.actuators):
        spec.delete(actuator)

    hinges = [j for j in spec.joints if j.type == mujoco.mjtJoint.mjJNT_HINGE]
    for joint in hinges:
        low, high = (float(v) for v in joint.actfrcrange)
        if not high > 0.0 or low != -high:
            raise ModelError(f"joint {joint.name} needs a symmetric actuatorfrcrange")
        spec.add_actuator(
            name=joint.name,
            target=joint.name,
            trntype=mujoco.mjtTrn.mjTRN_JOINT,
            ctrllimited=mujoco.mjtLimited.mjLIMITED_TRUE,
            ctrlrange=[low, high],
        )
        joint.solref_limit = [joint_limit_time_constant, _LIMIT_DAMPING_RATIO]

    # Keyframe controls were position targets for the old actuators; as torques
    # they would be meaningless, so reset poses carry zero control.
    for key in spec.keys:
        key.ctrl = np.zeros(len(hinges))
    return spec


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

    @classmethod
    def from_model(cls, model: mujoco.MjModel) -> RobotDescription:
        free = [j for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
        if len(free) != 1:
            raise ModelError("expected exactly one floating base joint")
        base_body_id = int(model.jnt_bodyid[free[0]])

        actuator_of_joint = {
            int(model.actuator_trnid[a, 0]): a
            for a in range(model.nu)
            if model.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT
        }
        joints = []
        for j in range(model.njnt):
            if model.jnt_type[j] != mujoco.mjtJoint.mjJNT_HINGE:
                continue
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j)
            if j not in actuator_of_joint:
                raise ModelError(f"hinge joint {name} has no actuator")
            if not model.jnt_limited[j]:
                raise ModelError(f"hinge joint {name} has no position limits")
            actuator = actuator_of_joint[j]
            joints.append(
                JointInfo(
                    name=name,
                    qpos_index=int(model.jnt_qposadr[j]),
                    dof_index=int(model.jnt_dofadr[j]),
                    actuator_index=actuator,
                    position_range=(float(model.jnt_range[j, 0]), float(model.jnt_range[j, 1])),
                    torque_limit=float(model.actuator_ctrlrange[actuator, 1]),
                )
            )
        return cls(
            base_body=mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, base_body_id),
            base_body_id=base_body_id,
            joints=tuple(joints),
            total_mass=float(model.body_subtreemass[base_body_id]),
        )
