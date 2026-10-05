"""An error-state extended Kalman filter for a legged robot's base.

Nominal state, all of the IMU (the G1's pelvis IMU):

    p  position (world)        v  velocity (world)
    R  orientation (body to world, as a quaternion)
    b  gyro bias (body)

Prediction, driven by the IMU (accelerometer f, gyro w):

    a = R f - g z      p += v dt + a dt^2/2      v += a dt      R <- R Exp((w - b) dt)

Errors are tracked to first order as dx = (dp, dv, dth, db), with the true
orientation R Exp(dth) (a body-frame perturbation):

    dp' = dv        dv' = -R [f]x dth        dth' = -[w - b]x dth - db        db' = noise

Measurements, one pair per foot in contact (r: foot relative to the IMU in
the body frame from the joint angles; u = (w - b) x r + dr/dt):

    anchor = p + R r                  the foot stays where it touched down
    0      = v + R u                  ... so it doesn't move (leg odometry)

with Jacobians H_pos = [I, 0, -R[r]x, 0] and H_vel = [0, I, -R[u]x, R[r]x].
While the robot stands still on both feet, the gyro's yaw axis reads its own
bias (``correct_zero_rate``). That is where the yaw-rate bias gets learned:
while walking it is barely observable (through the feet's sideways offset),
and foot slip got blamed on it. Only yaw: pitch and roll biases are observed
through the legs anyway, and a robot slowly tipping over passes as "still";
learning its tipping as pitch bias made it tip faster.

Why an EKF rather than a gravity-following tilt filter: while the robot walks,
its own acceleration looks like tilt to an accelerometer. Here tilt is
instead observed through the legs: a wrong tilt swings a foot 0.7 m away to
the wrong place. Heading is observable the same way, as long as the feet
don't slip; it is how far they slip that it drifts by.
"""

from __future__ import annotations

import numpy as np

from humanoid_teleop.common.config import EkfConfig
from humanoid_teleop.common.math import FloatArray, quat_normalize, quat_to_rotmat
from humanoid_teleop.estimation.rotations import (
    cross,
    quat_exp,
    quat_multiply,
    skew,
    tilt_from_gravity,
)

_I3 = np.eye(3)
P, V, TH, B = slice(0, 3), slice(3, 6), slice(6, 9), slice(9, 12)


class LeggedEkf:
    def __init__(self, config: EkfConfig, gravity: float) -> None:
        self._config = config
        self._gravity = np.array([0.0, 0.0, gravity])
        self.position = np.zeros(3)
        self.velocity = np.zeros(3)
        self.orientation = np.array([1.0, 0.0, 0.0, 0.0])
        self.gyro_bias = np.zeros(3)
        self.covariance = np.eye(12)

    @property
    def rotation(self) -> FloatArray:
        return quat_to_rotmat(self.orientation)

    def angular_velocity(self, gyro: FloatArray) -> FloatArray:
        """Body-frame angular velocity with the estimated bias removed."""
        return np.asarray(gyro - self.gyro_bias)

    def reset(self, position: FloatArray, accelerometer: FloatArray) -> None:
        """Level from gravity (if the reading is plausible), heading zero, at rest."""
        c = self._config
        g = float(np.linalg.norm(self._gravity))
        magnitude = float(np.linalg.norm(accelerometer))
        self.orientation = (
            tilt_from_gravity(accelerometer)
            if abs(magnitude - g) < 0.15 * g
            else np.array([1.0, 0.0, 0.0, 0.0])
        )
        self.position = np.asarray(position, dtype=np.float64).copy()
        self.velocity = np.zeros(3)
        self.gyro_bias = np.zeros(3)
        self.covariance = np.diag(
            [1e-6] * 3 + [1e-4] * 3 + [c.initial_tilt**2] * 3 + [c.initial_gyro_bias**2] * 3
        )

    def predict(self, gyro: FloatArray, accelerometer: FloatArray, dt: float) -> None:
        if dt <= 0.0:
            return
        c = self._config
        rotation = self.rotation
        omega = gyro - self.gyro_bias
        acceleration = rotation @ accelerometer - self._gravity
        self.position = self.position + self.velocity * dt + 0.5 * acceleration * dt * dt
        self.velocity = self.velocity + acceleration * dt
        self.orientation = quat_normalize(quat_multiply(self.orientation, quat_exp(omega * dt)))

        dynamics = np.zeros((12, 12))
        dynamics[P, V] = _I3
        dynamics[V, TH] = -rotation @ skew(accelerometer)
        dynamics[TH, TH] = -skew(omega)
        dynamics[TH, B] = -_I3
        transition = np.eye(12) + dynamics * dt
        noise = np.zeros(12)
        noise[V] = (c.accel_noise * dt) ** 2
        noise[TH] = (c.gyro_noise * dt) ** 2
        noise[B] = c.gyro_bias_walk**2 * dt
        self.covariance = transition @ self.covariance @ transition.T + np.diag(noise)

    def correct_foot(
        self,
        anchor: FloatArray,
        foot: FloatArray,
        foot_velocity: FloatArray,
        gyro: FloatArray,
        trust: float = 1.0,
    ) -> None:
        """A stance foot at ``anchor`` (world): ``foot`` and ``foot_velocity`` relative
        to the IMU in the body frame, from the joint angles. ``trust`` in (0, 1]
        scales the measurement's information."""
        c = self._config
        rotation = self.rotation
        relative = cross(gyro - self.gyro_bias, foot) + foot_velocity
        observe = np.zeros((6, 12))
        observe[0:3, P] = _I3
        observe[0:3, TH] = -rotation @ skew(foot)
        observe[3:6, V] = _I3
        observe[3:6, TH] = -rotation @ skew(relative)
        observe[3:6, B] = rotation @ skew(foot)
        residual = np.concatenate(
            [
                anchor - (self.position + rotation @ foot),
                -(self.velocity + rotation @ relative),
            ]
        )
        variance = np.array([c.foot_position_noise**2] * 3 + [c.foot_velocity_noise**2] * 3)
        self._update(observe, residual, variance / trust)

    def correct_zero_rate(self, gyro: FloatArray) -> None:
        """The robot is still: the gyro's yaw (body z) reading is its bias."""
        observe = np.zeros((1, 12))
        observe[0, B.start + 2] = 1.0
        residual = np.array([gyro[2] - self.gyro_bias[2]])
        self._update(observe, residual, np.array([self._config.still_rate_noise**2]))

    def _update(self, observe: FloatArray, residual: FloatArray, variance: FloatArray) -> None:
        innovation = observe @ self.covariance @ observe.T + np.diag(variance)
        gain = np.linalg.solve(innovation, observe @ self.covariance).T
        error = gain @ residual
        self.position = self.position + error[P]
        self.velocity = self.velocity + error[V]
        self.orientation = quat_normalize(quat_multiply(self.orientation, quat_exp(error[TH])))
        self.gyro_bias = self.gyro_bias + error[B]
        identity = np.eye(12)
        # Joseph form: stays symmetric and positive definite.
        keep = identity - gain @ observe
        self.covariance = keep @ self.covariance @ keep.T + gain @ np.diag(variance) @ gain.T
