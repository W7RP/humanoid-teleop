"""Simulated sensors: the robot as its own software would measure it.

Controllers and estimators should not read MuJoCo's state. They get what a
real G1 provides: joint encoders, the pelvis IMU (gyro and accelerometer)
and foot force sensors, each with noise. The real G1 has no foot force
sensors; they stand in for the contact detection that robots infer from
motor currents.

Every noise term is drawn from one seeded generator, and the constant IMU
biases are redrawn at each reset, so a run is repeatable (record and replay,
Milestone 9) and every reset is a fresh "power-on".
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from humanoid_teleop.common.config import SensorConfig
from humanoid_teleop.common.errors import ModelError
from humanoid_teleop.common.math import FloatArray
from humanoid_teleop.common.types import RobotState
from humanoid_teleop.simulation.mujoco_sim import MujocoSimulation


@dataclass(frozen=True)
class SensorReadings:
    time: float
    joint_positions: FloatArray  # rad, quantized
    joint_velocities: FloatArray  # rad/s
    joint_torques: FloatArray  # N m applied (motor current sensing), noise-free
    gyro: FloatArray  # (3,) rad/s, IMU frame (the pelvis axes)
    accelerometer: FloatArray  # (3,) m/s^2 specific force, IMU frame: +g up at rest
    foot_forces: FloatArray  # (2,) N normal force, (left, right)


class SensorSuite:
    def __init__(self, sim: MujocoSimulation, config: SensorConfig) -> None:
        self._sim = sim
        self._config = config
        gyro = self._sensor_id(config.gyro_sensor, mujoco.mjtSensor.mjSENS_GYRO)
        accel = self._sensor_id(config.accelerometer_sensor, mujoco.mjtSensor.mjSENS_ACCELEROMETER)
        model = sim.model
        if model.sensor_objid[gyro] != model.sensor_objid[accel]:
            raise ModelError("the gyro and accelerometer must sit on the same IMU site")
        self._gyro, self._accel = self._data_slice(gyro), self._data_slice(accel)
        site = int(model.sensor_objid[gyro])
        self.imu_site = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SITE, site) or ""
        self.noise_scale = config.noise_scale
        self._rng = np.random.default_rng(config.seed)
        self._gyro_bias = np.zeros(3)
        self._accel_bias = np.zeros(3)
        self.reset()

    @property
    def gyro_bias(self) -> FloatArray:
        """The current (unscaled) gyro bias: ground truth, for tests and display."""
        return self._gyro_bias.copy()

    def reset(self) -> None:
        """Re-seed and draw new constant biases: the robot is switched on again."""
        c = self._config
        self._rng = np.random.default_rng(c.seed)
        self._gyro_bias = self._rng.normal(0.0, c.gyro_bias, 3)
        self._accel_bias = self._rng.normal(0.0, c.accel_bias, 3)

    def read(self, state: RobotState | None = None) -> SensorReadings:
        """Readings now; ``state`` (this instant's ``sim.state()``) saves recomputing it."""
        c, k = self._config, self.noise_scale
        if state is None:
            state = self._sim.state()  # refreshes derived data, sensors included
        data = self._sim.data
        n = len(state.joint_positions)

        def noise(std: float, size: int) -> FloatArray:
            return (
                np.asarray(self._rng.normal(0.0, k * std, size)) if k * std > 0 else np.zeros(size)
            )

        positions = state.joint_positions + noise(c.encoder_position_noise, n)
        if c.encoder_resolution > 0.0 and k > 0.0:
            positions = np.round(positions / c.encoder_resolution) * c.encoder_resolution
        forces = np.array([foot.normal_force for foot in state.feet])
        return SensorReadings(
            time=state.time,
            joint_positions=positions,
            joint_velocities=state.joint_velocities + noise(c.encoder_velocity_noise, n),
            joint_torques=state.joint_torques.copy(),
            gyro=data.sensordata[self._gyro] + k * self._gyro_bias + noise(c.gyro_noise, 3),
            accelerometer=data.sensordata[self._accel]
            + k * self._accel_bias
            + noise(c.accel_noise, 3),
            foot_forces=np.maximum(0.0, forces + noise(c.foot_force_noise, 2)),
        )

    def _sensor_id(self, name: str, kind: mujoco.mjtSensor) -> int:
        model = self._sim.model
        sensor = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, name))
        if sensor < 0 or model.sensor_type[sensor] != kind:
            raise ModelError(f"robot model has no {kind.name} sensor named {name!r}")
        return sensor

    def _data_slice(self, sensor: int) -> slice:
        start = int(self._sim.model.sensor_adr[sensor])
        return slice(start, start + int(self._sim.model.sensor_dim[sensor]))
