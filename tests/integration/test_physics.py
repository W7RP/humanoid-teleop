"""Physical sanity of the simulated robot: gravity, contact, actuation, limits.

These are deterministic simulation tests; tolerances reflect the physics, not
flakiness.
"""

from __future__ import annotations

import mujoco
import numpy as np
import pytest

from humanoid_teleop.common.config import AppConfig
from humanoid_teleop.common.errors import ModelError
from humanoid_teleop.simulation.environment import FLOOR_GEOM, build_world_spec
from humanoid_teleop.simulation.mujoco_sim import MujocoSimulation

GRAVITY = 9.81


def _seconds(sim: MujocoSimulation, seconds: float) -> int:
    return round(seconds / sim.timestep)


def test_reset_pose_is_the_standing_keyframe(sim: MujocoSimulation) -> None:
    state = sim.state()
    assert state.time == 0.0
    assert state.base_position[2] == pytest.approx(0.79)
    np.testing.assert_array_equal(state.base_linear_velocity, 0.0)
    np.testing.assert_array_equal(state.joint_velocities, 0.0)
    assert not sim.is_fallen()


def test_free_fall_follows_gravity(sim: MujocoSimulation) -> None:
    """In flight the centre of mass falls at g whatever the joints are doing.

    MuJoCo integrates velocity before position (semi-implicit Euler), so after
    N steps from rest the drop is exactly g dt^2 N (N + 1) / 2, which is the
    continuous 0.5 g t^2 plus an O(dt) term.
    """
    sim.place_base(np.array([0.0, 0.0, 5.0]))
    com0 = sim.state().center_of_mass
    n = _seconds(sim, 0.3)
    sim.step(n)
    drop = com0[2] - sim.state().center_of_mass[2]
    assert drop == pytest.approx(GRAVITY * sim.timestep**2 * n * (n + 1) / 2, rel=1e-9)


def _horizontal_com_drift(config: AppConfig, timestep: float) -> float:
    """COM drift in flight under 0.2 s of large random joint torques."""
    spec = build_world_spec(config.simulation, config.scene, config.viewer, config.head_camera)
    spec.option.timestep = timestep
    sim = MujocoSimulation(spec.compile(), config.simulation, config.robot)
    sim.place_base(np.array([0.0, 0.0, 5.0]))
    com0 = sim.state().center_of_mass
    rng = np.random.default_rng(1)
    limits = sim.robot.torque_limits
    for _ in range(10):
        sim.set_joint_torques(rng.uniform(-0.5, 0.5, size=limits.shape) * limits)
        sim.step(_seconds(sim, 0.02))
    return float(np.linalg.norm(sim.state().center_of_mass[:2] - com0[:2]))


def test_internal_torques_conserve_horizontal_momentum(config: AppConfig) -> None:
    """With no external contact, joint torques cannot move the centre of mass sideways.

    The first-order integrator leaves an O(dt) error (about 8 mm here at 2 ms
    under violent torques); conservation shows as that error halving with dt.
    """
    coarse = _horizontal_com_drift(config, 0.002)
    fine = _horizontal_com_drift(config, 0.001)
    assert coarse < 0.02
    assert fine == pytest.approx(coarse / 2, rel=0.15)


def test_passive_robot_falls_and_comes_to_rest_on_the_floor(
    sim: MujocoSimulation, config: AppConfig
) -> None:
    """fall_test: zero torque from the standing pose must end lying on the ground."""
    sim.step(_seconds(sim, 3.0))
    assert sim.is_fallen()
    # With grippy feet it kneels first and topples over around 5 s.
    sim.step(_seconds(sim, 5.0))
    state = sim.state()
    # Collapsed onto the floor, not through it (how it lands varies with the model).
    assert 0.05 < state.base_position[2] < config.simulation.fall_height_threshold
    assert np.linalg.norm(state.base_linear_velocity) < 0.05
    # At rest the floor carries the whole weight: GRF_z = m g.
    weight = sim.robot.total_mass * GRAVITY
    assert state.ground_reaction_force[2] == pytest.approx(weight, rel=0.02)
    assert np.linalg.norm(state.ground_reaction_force[:2]) < 0.02 * weight


def test_reset_pose_stands_on_both_feet(sim: MujocoSimulation) -> None:
    floor = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_GEOM, FLOOR_GEOM)
    touching = set()
    for contact in sim.data.contact[: sim.data.ncon]:
        if floor in (contact.geom1, contact.geom2):
            other = contact.geom2 if contact.geom1 == floor else contact.geom1
            body = sim.model.geom_bodyid[other]
            touching.add(mujoco.mj_id2name(sim.model, mujoco.mjtObj.mjOBJ_BODY, body))
    assert touching == {"left_ankle_roll_link", "right_ankle_roll_link"}


def test_each_actuator_accelerates_its_joint_in_the_commanded_direction(
    sim: MujocoSimulation,
) -> None:
    zero = np.zeros(sim.robot.num_joints)
    sim.set_joint_torques(zero)
    sim.step()
    baseline = sim.state().joint_velocities
    for i, joint in enumerate(sim.robot.joints):
        sim.reset()
        torque = zero.copy()
        torque[i] = joint.torque_limit
        sim.set_joint_torques(torque)
        sim.step()
        delta = sim.state().joint_velocities[i] - baseline[i]
        assert delta > 0.0, f"{joint.name} did not respond to positive torque"


def test_torque_commands_are_clamped_to_actuator_limits(sim: MujocoSimulation) -> None:
    limits = sim.robot.torque_limits
    applied = sim.set_joint_torques(np.full(sim.robot.num_joints, 1e4))
    np.testing.assert_array_equal(applied, limits)
    sim.step()
    np.testing.assert_allclose(sim.state().joint_torques, limits)


@pytest.mark.parametrize("bad", [np.zeros(3), np.full(29, np.nan)])
def test_invalid_torque_commands_are_rejected(sim: MujocoSimulation, bad: np.ndarray) -> None:
    with pytest.raises(ValueError):
        sim.set_joint_torques(bad)


def test_joint_limits_stop_a_saturated_joint(sim: MujocoSimulation) -> None:
    sim.place_base(np.array([0.0, 0.0, 5.0]))
    i = sim.robot.joint_index("left_elbow_joint")
    upper = sim.robot.joints[i].position_range[1]
    torque = np.zeros(sim.robot.num_joints)
    torque[i] = sim.robot.joints[i].torque_limit
    sim.set_joint_torques(torque)
    peak = -np.inf
    for _ in range(_seconds(sim, 0.5)):
        sim.step()
        peak = max(peak, sim.state().joint_positions[i])
    # Settles on the limit. The soft constraint lets a ~44 rad/s impact
    # overshoot by ~0.08 rad (see joint_limit_time_constant in the config).
    assert sim.state().joint_positions[i] == pytest.approx(upper, abs=0.02)
    assert peak < upper + 0.1


def test_reset_restores_the_initial_state_exactly(sim: MujocoSimulation) -> None:
    initial = sim.state()
    sim.set_joint_torques(sim.robot.torque_limits * 0.3)
    sim.step(500)
    sim.reset()
    after = sim.state()
    assert after.time == 0.0
    np.testing.assert_array_equal(after.base_position, initial.base_position)
    np.testing.assert_array_equal(after.joint_positions, initial.joint_positions)
    np.testing.assert_array_equal(after.joint_velocities, 0.0)
    np.testing.assert_array_equal(sim.data.ctrl, 0.0)


def test_simulation_is_deterministic(world_model: mujoco.MjModel, config: AppConfig) -> None:
    def run() -> np.ndarray:
        sim = MujocoSimulation(world_model, config.simulation, config.robot)
        limits = sim.robot.torque_limits
        for k in range(1000):
            sim.set_joint_torques(0.2 * limits * np.sin(0.01 * k + np.arange(limits.size)))
            sim.step()
        return np.concatenate([sim.data.qpos, sim.data.qvel])

    np.testing.assert_array_equal(run(), run())


def test_reading_state_does_not_perturb_the_trajectory(
    world_model: mujoco.MjModel, config: AppConfig
) -> None:
    def run(observe: bool) -> np.ndarray:
        sim = MujocoSimulation(world_model, config.simulation, config.robot)
        for k in range(600):
            sim.set_joint_torques(0.1 * sim.robot.torque_limits * np.cos(0.02 * k))
            sim.step()
            if observe:
                sim.state()
        return np.concatenate([sim.data.qpos, sim.data.qvel])

    np.testing.assert_array_equal(run(observe=True), run(observe=False))


def test_fall_flag_uses_height_and_tilt(sim: MujocoSimulation) -> None:
    standing_height = sim.state().base_position[2]
    sim.place_base(np.array([0.0, 0.0, 0.3]))
    assert sim.is_fallen()  # too low

    sim.reset()
    pitched_70_deg = np.array([np.cos(np.radians(35)), 0.0, np.sin(np.radians(35)), 0.0])
    sim.place_base(np.array([0.0, 0.0, standing_height]), pitched_70_deg)
    assert sim.is_fallen()  # high enough, but jackknifed

    pitched_20_deg = np.array([np.cos(np.radians(10)), 0.0, np.sin(np.radians(10)), 0.0])
    sim.place_base(np.array([0.0, 0.0, standing_height]), pitched_20_deg)
    assert not sim.is_fallen()


def test_motors_cannot_drive_a_joint_past_its_speed_limit(sim: MujocoSimulation) -> None:
    sim.place_base(np.array([0.0, 0.0, 5.0]))
    i = sim.robot.joint_index("left_shoulder_yaw_joint")
    limit = sim.motors.velocity_limits[i]
    torque = np.zeros(sim.robot.num_joints)
    torque[i] = sim.robot.joints[i].torque_limit
    sim.set_joint_torques(torque)
    peak = 0.0
    for _ in range(_seconds(sim, 0.15)):
        sim.step()
        peak = max(peak, abs(sim.state().joint_velocities[i]))
    # Without the torque-speed curve this light link would exceed 100 rad/s.
    assert 0.9 * limit < peak <= 1.02 * limit


def test_push_changes_momentum_by_its_impulse(sim: MujocoSimulation) -> None:
    sim.place_base(np.array([0.0, 0.0, 5.0]))
    force, duration = 100.0, 0.1
    sim.apply_push("torso_link", np.array([force, 0.0, 0.0]), duration)
    sim.step(_seconds(sim, duration) + 10)
    com_velocity = sim.state().center_of_mass_velocity
    assert com_velocity[0] == pytest.approx(force * duration / sim.robot.total_mass, rel=1e-3)
    # Sideways drift is only the integrator's O(dt) momentum error (see docs).
    assert com_velocity[1] == pytest.approx(0.0, abs=1e-4)


def test_push_rejects_unknown_bodies_and_zero_duration(sim: MujocoSimulation) -> None:
    with pytest.raises(ModelError):
        sim.apply_push("tail", np.zeros(3), 0.1)
    with pytest.raises(ValueError, match="duration"):
        sim.apply_push("torso_link", np.zeros(3), 0.0)


def test_feet_report_contact_and_share_the_weight(sim: MujocoSimulation) -> None:
    sim.step(_seconds(sim, 0.3))
    left, right = sim.state().feet
    assert left.in_contact and right.in_contact
    assert left.contact_points.shape == (4, 3)
    assert left.normal_force + right.normal_force == pytest.approx(
        sim.state().ground_reaction_force[2], rel=0.02
    )


def test_place_base_moves_robot_and_zeroes_velocity(sim: MujocoSimulation) -> None:
    sim.step(200)
    sim.place_base(np.array([1.0, 2.0, 3.0]), np.array([0.0, 0.0, 0.0, 2.0]))
    state = sim.state()
    np.testing.assert_array_equal(state.base_position, [1.0, 2.0, 3.0])
    np.testing.assert_array_equal(state.base_orientation, [0.0, 0.0, 0.0, 1.0])
    np.testing.assert_array_equal(sim.data.qvel, 0.0)
