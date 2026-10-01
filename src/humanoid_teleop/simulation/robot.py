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

from pathlib import Path

import mujoco
import numpy as np

from humanoid_teleop.common.errors import ModelError
from humanoid_teleop.common.types import JointInfo, RobotDescription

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


def describe_robot(model: mujoco.MjModel) -> RobotDescription:
    """Extract the actuated joints and base of a compiled robot model."""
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
    return RobotDescription(
        base_body=mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, base_body_id),
        base_body_id=base_body_id,
        joints=tuple(joints),
        total_mass=float(model.body_subtreemass[base_body_id]),
    )
