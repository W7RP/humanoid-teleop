"""Upper-body teleoperation end to end: operator pose -> retargeting -> IK -> balance -> physics.

Poses are stepped in simulated time (SimClockTeleopInput), so every run is
deterministic. Thresholds sit above the values measured when tuning (see
docs/retargeting.md).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from pathlib import Path

import mujoco
import numpy as np
import pytest

from humanoid_teleop.__main__ import main
from humanoid_teleop.app.perception_pipeline import PerceptionPipeline, open_pose_source
from humanoid_teleop.app.session import SimulationSession
from humanoid_teleop.app.teleop_input import SimClockTeleopInput
from humanoid_teleop.common.config import AppConfig
from humanoid_teleop.control.balance import BalanceStatus
from humanoid_teleop.perception.synthetic import SyntheticPoseSource

SessionFactory = Callable[[AppConfig, str], SimulationSession]


@pytest.fixture
def make_session() -> Iterator[SessionFactory]:
    """Teleoperated sessions that are always closed.

    Closing matters: a MediaPipe landmarker left for the garbage collector
    finalizes on whatever thread collects it and can deadlock there.
    """
    sessions: list[SimulationSession] = []

    def make(config: AppConfig, source: str) -> SimulationSession:
        session = SimulationSession(config)
        pipeline = PerceptionPipeline(open_pose_source(source, config), config, "none")
        session.attach_teleop(SimClockTeleopInput(pipeline))
        sessions.append(session)
        return session

    yield make
    for session in sessions:
        session.close()


def _arm_body_contacts(session: SimulationSession) -> int:
    model, data = session.simulation.model, session.simulation.data
    count = 0
    for contact in data.contact[: data.ncon]:
        names = [
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[g]) or ""
            for g in (contact.geom1, contact.geom2)
        ]
        arm = [any(p in n for p in ("shoulder", "elbow", "wrist")) for n in names]
        if any(arm) and all(names):  # an arm touching another robot body
            count += 1
    return count


def _run(session: SimulationSession, seconds: float) -> dict[str, list[float]]:
    errors: dict[str, list[float]] = {"left": [], "right": []}
    for _ in range(round(seconds / 0.04)):
        session.advance(20)
        status = session.status()
        assert not status.fallen
        assert _arm_body_contacts(session) == 0
        assert status.teleop is not None
        for side, error in status.teleop.hand_errors.items():
            errors[side].append(error)
    return errors


@pytest.mark.parametrize(
    ("motion", "median_mm"),
    [
        ("arms", 15.0),
        ("wave", 25.0),
        ("look", 15.0),
        ("lean", 15.0),
        ("squat", 30.0),
        # While the robot walks its arms follow through a 0.5 s low-pass that
        # leaves out the operator's arm swing on purpose (locomotion.upper_smoothing).
        ("walk", 150.0),
    ],
)
def test_robot_follows_the_operator_without_falling_or_self_contact(
    config: AppConfig, motion: str, median_mm: float, make_session: SessionFactory
) -> None:
    session = make_session(config, f"synthetic:{motion}")
    _run(session, 1.0)  # settle and pick up the operator
    errors = _run(session, 5.0)
    status = session.status()
    assert status.teleop is not None and status.teleop.active
    for side, values in errors.items():
        assert 1000 * float(np.median(values)) < median_mm, side
    walking = motion == "walk"  # walking in place walks the robot
    expected = (
        {BalanceStatus.WALKING} if walking else {BalanceStatus.STABLE, BalanceStatus.RECOVERING}
    )
    assert status.balance_status in expected


def test_wave_raises_the_robots_right_arm(config: AppConfig, make_session: SessionFactory) -> None:
    session = make_session(config, "synthetic:wave")
    _run(session, 2.0)
    robot = session.simulation.robot
    q = session.status().state.joint_positions
    teleop = session.status().teleop
    assert teleop is not None and teleop.result is not None
    hand_goal = teleop.result.arms["right"].goal_hand
    assert hand_goal[2] > 0.3  # above the shoulder
    assert abs(q[robot.joint_index("right_shoulder_roll_joint")]) > 1.5


def test_looking_around_turns_the_waist(config: AppConfig, make_session: SessionFactory) -> None:
    session = make_session(config, "synthetic:look")
    yaws = []
    for _ in range(100):
        session.advance(50)
        yaws.append(
            session.status().state.joint_positions[
                session.simulation.robot.joint_index("waist_yaw_joint")
            ]
        )
    gain = config.retargeting.head_yaw_to_waist_yaw
    assert math.degrees(max(yaws)) == pytest.approx(45.0 * gain, abs=5.0)
    assert math.degrees(min(yaws)) == pytest.approx(-45.0 * gain, abs=5.0)


def test_switching_teleop_off_returns_the_arms_to_posture(
    config: AppConfig, make_session: SessionFactory
) -> None:
    session = make_session(config, "synthetic:arms")
    _run(session, 2.0)
    session.teleop_enabled = False
    session.advance(1000)
    status = session.status()
    assert status.teleop is not None and not status.teleop.active
    robot = session.simulation.robot
    arm = [i for i, n in enumerate(robot.joint_names) if "shoulder" in n or "elbow" in n]
    posture = session.posture
    assert np.max(np.abs(status.state.joint_positions[arm] - posture[arm])) < math.radians(5.0)


def test_operator_leaving_times_out_to_posture(config: AppConfig) -> None:
    session = SimulationSession(config)
    source = SyntheticPoseSource("arms", config.synthetic, duration=1.0)  # leaves at 1 s
    pipeline = PerceptionPipeline(source, config, "none")
    session.attach_teleop(SimClockTeleopInput(pipeline))
    try:
        _check_timeout(session, config)
    finally:
        session.close()


def _check_timeout(session: SimulationSession, config: AppConfig) -> None:
    session.advance(500)
    assert session.status().teleop is not None
    assert session.status().teleop.active  # type: ignore[union-attr]
    session.advance(round((1.0 + config.retargeting.pose_timeout) / session.simulation.timestep))
    status = session.status()
    assert status.teleop is not None and not status.teleop.active


def test_teleoperated_runs_are_deterministic(
    config: AppConfig, make_session: SessionFactory
) -> None:
    def run() -> np.ndarray:
        session = make_session(config, "synthetic:wave")
        session.advance(1500)
        data = session.simulation.data
        return np.concatenate([data.qpos, data.qvel])

    np.testing.assert_array_equal(run(), run())


@pytest.mark.mediapipe
def test_real_signer_video_drives_the_right_arm(
    mediapipe_config: AppConfig, media: Path, make_session: SessionFactory
) -> None:
    session = make_session(mediapipe_config, str(media / "signer_upper_body.mp4"))
    _run(session, 2.5)
    status = session.status()
    assert status.teleop is not None and status.teleop.active
    robot = session.simulation.robot
    q = status.state.joint_positions
    # The signer's right arm is raised with the elbow bent ~95 deg; the G1's
    # elbow is straight at 90 deg (pi/2), so a bent elbow reads well below that.
    assert q[robot.joint_index("right_elbow_joint")] < math.radians(30.0)
    assert status.teleop.result is not None and "right" in status.teleop.result.arms
    assert status.balance_status is BalanceStatus.STABLE


def test_headless_cli_with_teleop() -> None:
    assert main(["headless", "--duration", "1", "--teleop", "synthetic:arms"]) == 0
