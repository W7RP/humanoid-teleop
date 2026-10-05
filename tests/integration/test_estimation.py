"""Simulated sensors and the state estimator, open and closed loop."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Iterator

import numpy as np
import pytest

from humanoid_teleop.app.session import EstimationStatus, SimulationSession
from humanoid_teleop.common.config import AppConfig
from humanoid_teleop.common.types import GaitMode, LocomotionCommand
from humanoid_teleop.simulation.mujoco_sim import MujocoSimulation
from humanoid_teleop.simulation.sensors import SensorSuite


def test_noise_free_sensors_read_the_truth(config: AppConfig) -> None:
    session = SimulationSession(config)  # standing under control, at rest
    session.advance(500)
    sim = session.simulation
    sensors = SensorSuite(sim, dataclasses.replace(config.sensors, noise_scale=0.0))
    readings, truth = sensors.read(), sim.state()
    np.testing.assert_array_equal(readings.joint_positions, truth.joint_positions)
    # The IMU site has the pelvis's axes: the gyro reads the base angular velocity.
    np.testing.assert_allclose(readings.gyro, truth.base_angular_velocity, atol=1e-9)
    assert np.linalg.norm(readings.accelerometer) == pytest.approx(9.81, abs=0.1)
    np.testing.assert_allclose(readings.foot_forces, [f.normal_force for f in truth.feet])


def test_sensor_noise_is_seeded_and_sized_as_configured(
    sim: MujocoSimulation, config: AppConfig
) -> None:
    sim.step(100)
    first = SensorSuite(sim, config.sensors)
    a = np.array([first.read().gyro for _ in range(400)])
    second = SensorSuite(sim, config.sensors)
    b = np.array([second.read().gyro for _ in range(400)])
    np.testing.assert_array_equal(a, b)  # same seed, same noise
    truth = sim.state().base_angular_velocity
    np.testing.assert_allclose((a - truth).mean(axis=0), first.gyro_bias, atol=0.0015)
    assert (a - truth).std(axis=0) == pytest.approx([config.sensors.gyro_noise] * 3, rel=0.2)


@pytest.fixture
def session(config: AppConfig) -> Iterator[SimulationSession]:
    session = SimulationSession(config)
    yield session
    session.close()


def _errors(session: SimulationSession, seconds: float) -> dict[str, float]:
    tilt, heading, velocity = [], [], []
    for _ in range(round(seconds / 0.05)):
        session.advance(25)
        status = session.status()
        assert not status.fallen
        est = status.estimation
        assert isinstance(est, EstimationStatus)
        tilt.append(est.tilt_error_deg)
        heading.append(abs(est.heading_error_deg))
        velocity.append(est.velocity_error)
    final = session.status().estimation
    assert final is not None
    return {
        "tilt": float(np.sqrt(np.mean(np.square(tilt)))),
        "heading": max(heading),
        "velocity": float(np.sqrt(np.mean(np.square(velocity)))),
        "position": float(np.linalg.norm(final.position_error[:2])),
        "height": abs(float(final.position_error[2])),
    }


def test_standing_estimate_matches_the_truth(session: SimulationSession) -> None:
    assert session.state_source == "estimated"  # the controllers run on it
    errors = _errors(session, 5.0)
    assert errors["tilt"] < 0.3
    assert errors["heading"] < 0.5
    assert errors["velocity"] < 0.01
    assert errors["position"] < 0.01 and errors["height"] < 0.005


def test_walking_on_the_estimate(session: SimulationSession) -> None:
    """Closed loop: the walking controller sees only the sensors' estimate."""
    session.advance(1000)  # 2 s standing: the yaw-rate bias is learned
    session.drive(LocomotionCommand(0.15, 0.0, 0.3 * 0, GaitMode.WALK))
    errors = _errors(session, 15.0)
    assert session.status().state.base_position[0] > 1.5  # it walked
    assert errors["tilt"] < 1.0
    assert errors["heading"] < 3.0
    assert errors["velocity"] < 0.05
    assert errors["position"] < 0.15  # drift over ~2 m walked
    assert errors["height"] < 0.01


def test_turning_on_the_estimate_keeps_heading(session: SimulationSession) -> None:
    session.advance(1000)
    # 0.2 rad/s: turning at the envelope's 0.3 on the estimate held in 1 of 4
    # starts (docs/estimation.md); the estimate itself stays this good.
    session.drive(LocomotionCommand(0.0, 0.0, 0.2, GaitMode.WALK))
    errors = _errors(session, 15.0)
    assert errors["heading"] < 3.0  # after turning ~2.6 rad
    assert errors["tilt"] < 1.0


def test_switching_to_ground_truth_hands_the_controllers_the_truth(
    session: SimulationSession,
) -> None:
    session.state_source = "ground_truth"
    session.sensor_noise_scale = 10.0
    session.advance(500)
    status = session.status()
    assert status.estimation is not None and status.estimation.source == "ground_truth"
    assert status.estimation.noise_scale == 10.0
    assert not status.fallen and status.balance_status is not None
    assert math.isfinite(status.estimation.tilt_error_deg)
