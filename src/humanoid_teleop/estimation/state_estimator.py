"""The robot's state from its sensors alone: what the controllers consume.

Per control step:

1. Leg kinematics: the measured joint angles give each foot's position and
   velocity relative to the IMU, in the body frame.
2. Contact: each foot's force, with hysteresis (on above, off below).
3. The EKF (``ekf.py``) predicts with the IMU and corrects with every foot in
   contact. A foot is trusted in proportion to its share of the load, since a
   foot touching down or lifting off carries little and still moves.
4. Base pose and velocity, COM, feet and contact points follow from the
   filter's IMU state and the kinematics.

The estimate's world frame is where the robot was switched on: level, at the
starting position, heading zero. In the simulation that coincides with the
true frame at reset, which makes the errors directly comparable.
"""

from __future__ import annotations

import math

import numpy as np

from humanoid_teleop.common.config import EstimationConfig, RobotConfig
from humanoid_teleop.common.math import FloatArray
from humanoid_teleop.common.types import FootState, RobotState
from humanoid_teleop.estimation.ekf import LeggedEkf
from humanoid_teleop.estimation.rotations import cross
from humanoid_teleop.kinematics.robot_model import KinematicModel
from humanoid_teleop.simulation.sensors import SensorReadings

_FOOT_NAMES = ("left", "right")
_MIN_TRUST = 0.05


class StateEstimator:
    def __init__(
        self,
        config: EstimationConfig,
        robot_config: RobotConfig,
        kinematics: KinematicModel,
        *,
        gravity: float,
        start_position: FloatArray,
        imu_site: str,
    ) -> None:
        self._config = config
        self._kin = kinematics
        self._start = np.asarray(start_position, dtype=np.float64)
        self._feet = tuple(
            kinematics.body_id(foot.body)
            for foot in (robot_config.left_foot, robot_config.right_foot)
        )
        self._sole_height = [kinematics.sole_height(body) for body in self._feet]
        self._imu = kinematics.site_id(imu_site)
        self.ekf = LeggedEkf(config.ekf, gravity)
        self._contact = [False, False]
        self._force = np.zeros(2)  # low-passed foot forces
        self._anchor: list[FloatArray | None] = [None, None]
        self._time: float | None = None
        self.last: RobotState | None = None

    @property
    def contacts(self) -> tuple[bool, bool]:
        return self._contact[0], self._contact[1]

    def reset(self) -> None:
        """Forget everything; the next reading starts the estimate over."""
        self._time = None
        self._contact = [False, False]
        self._force = np.zeros(2)
        self._anchor = [None, None]
        self.last = None

    def update(self, readings: SensorReadings) -> RobotState:
        kin = self._kin
        # Body-frame kinematics: the base at the origin, unrotated and not
        # turning, so positions and velocities are relative and in body axes.
        kin.set_configuration(readings.joint_positions)
        kin.set_motion(readings.joint_velocities, np.zeros(3))
        imu, _ = kin.site_motion(self._imu)

        previous = self._time
        self._time = readings.time
        if previous is None:
            self.ekf.reset(self._start + imu, readings.accelerometer)
            self._force = readings.foot_forces.copy()
        else:
            dt = readings.time - previous
            self.ekf.predict(readings.gyro, readings.accelerometer, dt)
            tau = self._config.contact_filter_time
            alpha = 1.0 - math.exp(-dt / tau) if tau > 0.0 else 1.0
            self._force = self._force + alpha * (readings.foot_forces - self._force)

        self._update_contacts(self._force)
        total = max(float(np.sum(readings.foot_forces)), 1.0)
        for i, body in enumerate(self._feet):
            if not self._contact[i]:
                self._anchor[i] = None
                continue
            foot = kin.body_pose(body)[0] - imu
            foot_velocity = kin.body_velocity(body)
            if self._anchor[i] is None:
                touchdown = self.ekf.position + self.ekf.rotation @ foot
                touchdown[2] = self._sole_height[i]  # flat floor at z = 0
                self._anchor[i] = touchdown
            anchor = self._anchor[i]
            assert anchor is not None
            trust = max(float(readings.foot_forces[i]) / total, _MIN_TRUST)
            self.ekf.correct_foot(anchor, foot, foot_velocity, readings.gyro, trust)

        if all(self._contact) and self._still(readings):
            self.ekf.correct_zero_rate(readings.gyro)

        state = self._state(readings, imu)
        self.last = state
        return state

    def _still(self, readings: SensorReadings) -> bool:
        """Joints quiet, and the gyro near its bias: not settling, not swaying."""
        c = self._config.ekf
        rate = np.abs(self.ekf.angular_velocity(readings.gyro))
        return bool(
            np.max(np.abs(readings.joint_velocities)) < c.still_joint_speed
            and np.max(rate) < c.still_rate_gate
        )

    def _update_contacts(self, forces: FloatArray) -> None:
        c = self._config
        for i, force in enumerate(forces):
            if self._contact[i]:
                self._contact[i] = force > c.contact_off_force
            else:
                self._contact[i] = force > c.contact_on_force

    def _state(self, readings: SensorReadings, imu: FloatArray) -> RobotState:
        """Everything in the world frame, from the filter's IMU state and the
        body-frame kinematics (posed at the origin, unrotated)."""
        kin, ekf = self._kin, self.ekf
        rotation = ekf.rotation
        omega = ekf.angular_velocity(readings.gyro)
        base = ekf.position - rotation @ imu
        base_velocity = ekf.velocity - rotation @ cross(omega, imu)

        def world_velocity(point: FloatArray, relative: FloatArray) -> FloatArray:
            return np.asarray(base_velocity + rotation @ (cross(omega, point) + relative))

        com, com_velocity = kin.center_of_mass()
        feet = []
        for i, body in enumerate(self._feet):
            foot, foot_rotation = kin.body_pose(body)
            world_rotation = rotation @ foot_rotation
            feet.append(
                FootState(
                    name=_FOOT_NAMES[i],
                    position=base + rotation @ foot,
                    yaw=math.atan2(world_rotation[1, 0], world_rotation[0, 0]),
                    contact_points=base + kin.sole_points(body) @ rotation.T,
                    in_contact=self._contact[i],
                    normal_force=float(readings.foot_forces[i]),
                )
            )
        return RobotState(
            time=readings.time,
            base_position=base,
            base_orientation=ekf.orientation.copy(),
            base_linear_velocity=base_velocity,
            base_angular_velocity=omega,
            joint_positions=readings.joint_positions,
            joint_velocities=readings.joint_velocities,
            joint_torque_commands=readings.joint_torques,
            joint_torques=readings.joint_torques,
            center_of_mass=base + rotation @ com,
            center_of_mass_velocity=world_velocity(com, com_velocity),
            ground_reaction_force=np.array([0.0, 0.0, float(np.sum(readings.foot_forces))]),
            feet=(feet[0], feet[1]),
        )
