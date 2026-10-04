"""Leg inverse kinematics: joint angles that put a foot at a pose relative to the pelvis.

A foot pose (position and yaw, sole flat) is three point targets on the foot
body: its origin and points 10 cm forward and 5 cm sideways. Six joints, nine
consistent equations: the damped least-squares solver handles the tall
Jacobian.
"""

from __future__ import annotations

import math

import numpy as np

from humanoid_teleop.common.math import FloatArray
from humanoid_teleop.kinematics.robot_model import KinematicModel
from humanoid_teleop.retargeting.ik import IKSettings, InverseKinematics, PositionTask

LEG_PARTS = ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
_FOOT_POINTS = (np.zeros(3), np.array([0.1, 0.0, 0.0]), np.array([0.0, 0.05, 0.0]))


def yaw_matrix(yaw: float) -> FloatArray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


class LegKinematics:
    def __init__(
        self,
        kinematics: KinematicModel,
        posture: FloatArray,
        foot_bodies: dict[str, str],
        iterations: int,
        damping: float,
    ) -> None:
        robot = kinematics.robot
        self._posture = np.asarray(posture, dtype=np.float64)
        pelvis = kinematics.body_id(robot.base_body)
        settings = IKSettings(
            max_iterations=iterations,
            tolerance=0.0005,
            restart_threshold=math.inf,
            damping=damping,
            posture_weight=0.0,
            max_step=0.3,
            limit_margin=0.01,
        )
        self.joints = {
            side: np.array([robot.joint_index(f"{side}_{part}_joint") for part in LEG_PARTS])
            for side in foot_bodies
        }
        self._foot = {side: kinematics.body_id(body) for side, body in foot_bodies.items()}
        self._solvers = {
            side: InverseKinematics(kinematics, joints, pelvis, self._posture[joints], settings)
            for side, joints in self.joints.items()
        }
        self._current = {side: self._posture[joints].copy() for side, joints in self.joints.items()}

    def reset(self, joint_positions: FloatArray) -> None:
        for side, joints in self.joints.items():
            self._current[side] = np.asarray(joint_positions[joints], dtype=np.float64).copy()

    def solve(
        self,
        side: str,
        pelvis_position: FloatArray,
        pelvis_rotation: FloatArray,
        foot_position: FloatArray,
        foot_yaw: float,
    ) -> FloatArray:
        """Joint angles of ``side``'s leg (warm-started from the last solution)."""
        foot_rotation = yaw_matrix(foot_yaw)
        tasks = [
            PositionTask(
                self._foot[side],
                point,
                pelvis_rotation.T @ (foot_position + foot_rotation @ point - pelvis_position),
                1.0,
            )
            for point in _FOOT_POINTS
        ]
        result = self._solvers[side].solve(tasks, self._current[side], self._posture)
        self._current[side] = result.joint_positions
        return result.joint_positions
