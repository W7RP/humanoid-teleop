"""A kinematic and dynamic model of the robot, separate from the simulation.

Real robot software computes forward kinematics, Jacobians and gravity
torques from a model of the robot (Pinocchio, RBDL, ...). Here MuJoCo plays
that library role: this class owns its own ``MjData`` built from the same
robot description and never reads or writes the simulation's state. Callers
pass in the configuration they want evaluated (measured or hypothetical).
"""

from __future__ import annotations

import itertools

import mujoco
import numpy as np

from humanoid_teleop.common.errors import ModelError
from humanoid_teleop.common.math import FloatArray
from humanoid_teleop.common.types import RobotDescription

_IDENTITY_QUAT = np.array([1.0, 0.0, 0.0, 0.0])


class KinematicModel:
    def __init__(self, model: mujoco.MjModel, robot: RobotDescription) -> None:
        self._model = model
        self._data = mujoco.MjData(model)
        self._robot = robot
        base_joint = model.body_jntadr[robot.base_body_id]
        self._base_qpos = int(model.jnt_qposadr[base_joint])
        self._jac_pos = np.zeros((3, model.nv))
        self._bias = np.zeros(model.nv)

    @property
    def robot(self) -> RobotDescription:
        return self._robot

    def body_id(self, name: str) -> int:
        body = int(mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_BODY, name))
        if body < 0:
            raise ModelError(f"robot model has no body {name!r}")
        return body

    def set_configuration(
        self, joint_positions: FloatArray, base_orientation: FloatArray | None = None
    ) -> None:
        """Pose the model: joints as given, base at the origin with this orientation."""
        qpos = self._data.qpos
        qpos[self._base_qpos : self._base_qpos + 3] = 0.0
        orientation = _IDENTITY_QUAT if base_orientation is None else base_orientation
        qpos[self._base_qpos + 3 : self._base_qpos + 7] = orientation
        qpos[self._robot.qpos_indices] = joint_positions
        self._data.qvel[:] = 0.0
        mujoco.mj_kinematics(self._model, self._data)
        mujoco.mj_comPos(self._model, self._data)
        mujoco.mj_comVel(self._model, self._data)  # zero velocity: no Coriolis terms in rne

    def set_motion(self, joint_velocities: FloatArray, base_angular_velocity: FloatArray) -> None:
        """Joint and base angular velocity (base frame) for the posed model; the base
        itself does not translate, so velocities below are relative to the base."""
        qvel = self._data.qvel
        qvel[:] = 0.0
        base_dof = self._model.jnt_dofadr[self._model.body_jntadr[self._robot.base_body_id]]
        qvel[base_dof + 3 : base_dof + 6] = base_angular_velocity
        qvel[self._robot.dof_indices] = joint_velocities
        mujoco.mj_comVel(self._model, self._data)
        mujoco.mj_subtreeVel(self._model, self._data)

    def center_of_mass(self) -> tuple[FloatArray, FloatArray]:
        """Whole-robot COM relative to the base origin (world axes) and its velocity
        relative to the base (after ``set_motion``)."""
        base = self._robot.base_body_id
        return (
            self._data.subtree_com[base].copy(),
            self._data.subtree_linvel[base].copy(),
        )

    def body_pose(self, body: int) -> tuple[FloatArray, FloatArray]:
        """Origin position (relative to the base, world axes) and rotation matrix."""
        return self._data.xpos[body].copy(), self._data.xmat[body].reshape(3, 3).copy()

    def body_velocity(self, body: int) -> FloatArray:
        """Linear velocity of ``body``'s origin relative to the base (world axes)."""
        velocity = np.zeros(6)
        mujoco.mj_objectVelocity(
            self._model, self._data, mujoco.mjtObj.mjOBJ_BODY, body, velocity, 0
        )
        return velocity[3:].copy()

    def site_id(self, name: str) -> int:
        site = int(mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_SITE, name))
        if site < 0:
            raise ModelError(f"robot model has no site {name!r}")
        return site

    def site_motion(self, site: int) -> tuple[FloatArray, FloatArray]:
        """A site's position and linear velocity, both relative to the base (world axes)."""
        velocity = np.zeros(6)
        mujoco.mj_objectVelocity(
            self._model, self._data, mujoco.mjtObj.mjOBJ_SITE, site, velocity, 0
        )
        return self._data.site_xpos[site].copy(), velocity[3:].copy()

    def sole_points(self, body: int) -> FloatArray:
        """Lowest points of ``body``'s collision spheres (relative to the base) (N, 3)."""
        model, data = self._model, self._data
        spheres = [
            g
            for g in range(model.ngeom)
            if model.geom_bodyid[g] == body
            and (model.geom_contype[g] or model.geom_conaffinity[g])
            and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE
        ]
        if not spheres:
            raise ModelError(f"body {body} has no collision spheres")
        points = np.array(data.geom_xpos[spheres], dtype=np.float64)
        points[:, 2] -= model.geom_size[spheres, 0]
        return points

    def sole_height(self, body: int) -> float:
        """Height of ``body``'s origin above the floor when its soles rest flat on it."""
        model = self._model
        lowest = [
            float(model.geom_pos[g, 2] - model.geom_size[g, 0])
            for g in range(model.ngeom)
            if model.geom_bodyid[g] == body and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE
        ]
        if not lowest:
            raise ModelError(f"body {body} has no collision spheres")
        return -min(lowest)

    def point(self, body: int, offset: FloatArray, frame: int) -> FloatArray:
        """A point fixed in ``body`` (at ``offset``), expressed in ``frame``'s coordinates."""
        world = self._data.xpos[body] + self._data.xmat[body].reshape(3, 3) @ offset
        return self._to_frame(world, frame)

    def point_jacobian(
        self, body: int, offset: FloatArray, frame: int, joints: np.ndarray
    ) -> FloatArray:
        """d point / d q for the given joints (RobotDescription indices), in ``frame`` axes.

        Valid when the joints don't move ``frame`` itself (e.g. arm joints with
        the torso as frame), which is how the IK uses it.
        """
        world = self._data.xpos[body] + self._data.xmat[body].reshape(3, 3) @ offset
        mujoco.mj_jac(self._model, self._data, self._jac_pos, None, world, body)
        rotation = self._data.xmat[frame].reshape(3, 3)
        dofs = self._robot.dof_indices[joints]
        return np.asarray(rotation.T @ self._jac_pos[:, dofs])

    def collision_corners(self, body: int, frame: int) -> FloatArray:
        """Corners of the bounding boxes of ``body``'s collision geoms, in ``frame`` (N, 3)."""
        model, data = self._model, self._data
        corners = []
        for geom in range(model.ngeom):
            if model.geom_bodyid[geom] != body:
                continue
            if not (model.geom_contype[geom] or model.geom_conaffinity[geom]):
                continue
            center, half = model.geom_aabb[geom, :3], model.geom_aabb[geom, 3:]
            rotation = data.geom_xmat[geom].reshape(3, 3)
            for signs in itertools.product((-1.0, 1.0), repeat=3):
                local = center + np.array(signs) * half
                corners.append(self._to_frame(data.geom_xpos[geom] + rotation @ local, frame))
        return np.array(corners).reshape(-1, 3)

    def generalized_gravity(self) -> FloatArray:
        """Gravity in generalized coordinates (nv: 6 floating-base rows, then joints)."""
        mujoco.mj_rne(self._model, self._data, 0, self._bias)
        return self._bias.copy()

    def body_jacobian(self, body: int) -> FloatArray:
        """(6, nv) Jacobian of ``body``'s origin: linear rows, then angular, world axes."""
        jacp = np.zeros((3, self._model.nv))
        jacr = np.zeros((3, self._model.nv))
        mujoco.mj_jacBody(self._model, self._data, jacp, jacr, body)
        return np.vstack([jacp, jacr])

    def joint_rows(self, generalized: FloatArray) -> FloatArray:
        """The entries of a generalized (nv) vector that belong to the actuated joints."""
        return np.asarray(generalized[self._robot.dof_indices])

    def gravity_torques(self) -> FloatArray:
        """Joint torques that hold the current configuration still against gravity.

        Computed as if the base were fixed in space. That is exact for every
        joint whose outboard links are free (arms, waist, a swinging leg), and
        not for the legs in stance, which also carry the body.
        """
        mujoco.mj_rne(self._model, self._data, 0, self._bias)
        return np.asarray(self._bias[self._robot.dof_indices])

    def _to_frame(self, world_point: FloatArray, frame: int) -> FloatArray:
        rotation = self._data.xmat[frame].reshape(3, 3)
        return np.asarray(rotation.T @ (world_point - self._data.xpos[frame]))
