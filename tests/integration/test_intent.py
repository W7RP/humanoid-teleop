"""Intent recognition end to end: scenario accuracy, robot effects, real footage."""

from __future__ import annotations

import math
from collections.abc import Iterator
from pathlib import Path

import pytest

from humanoid_teleop.app.perception_pipeline import PerceptionPipeline, open_pose_source
from humanoid_teleop.app.session import SimulationSession
from humanoid_teleop.app.teleop_input import SimClockTeleopInput
from humanoid_teleop.common.config import AppConfig
from humanoid_teleop.control.balance import BalanceStatus
from humanoid_teleop.experiments.intent_accuracy import evaluate
from humanoid_teleop.motion.intent import Intent


@pytest.mark.parametrize(("noise_mm", "settled_exact"), [(0.0, 1.0), (10.0, 0.99)])
def test_scenario_is_recognized(config: AppConfig, noise_mm: float, settled_exact: float) -> None:
    report = evaluate(config, noise_mm)
    assert report.settled_exact_match >= settled_exact
    for score in report.scores:
        assert score.missed_segments == 0, score.intent
        assert score.settled_recall >= 0.99, score.intent
        assert score.settled_false_positive_rate <= 0.01, score.intent
    # Only the arm passing through the reach zone on its way to and from a point.
    assert sum(score.spurious for score in report.scores) <= 2
    assert report.walk_velocity_ripple < 0.02


@pytest.fixture
def scenario_session(config: AppConfig) -> Iterator[SimulationSession]:
    session = SimulationSession(config)
    pipeline = PerceptionPipeline(
        open_pose_source("synthetic:scenario", config), config, "one_euro"
    )
    session.attach_teleop(SimClockTeleopInput(pipeline))
    yield session
    session.close()


def _advance_to(session: SimulationSession, seconds: float) -> None:
    session.advance(round((seconds - session.simulation.time) / session.simulation.timestep))


def test_crouch_lowers_the_robot_and_it_rises_again(scenario_session: SimulationSession) -> None:
    session = scenario_session
    _advance_to(session, 17.0)
    standing = session.status().base_height
    _advance_to(session, 21.5)  # inside the crouch segment (18.5-22.5 s)
    crouched = session.status()
    assert crouched.teleop is not None and crouched.teleop.intent is not None
    assert Intent.CROUCH in crouched.teleop.intent.active
    assert standing - crouched.base_height > 0.15
    assert crouched.balance_status is BalanceStatus.STABLE
    _advance_to(session, 25.0)
    assert session.status().base_height == pytest.approx(standing, abs=0.01)


def test_walking_in_place_walks_the_robot_and_stopping_stands_it(
    scenario_session: SimulationSession,
) -> None:
    """The whole scenario: walk, run, turn, strafe and stop, without a fall.

    On the simulator's true state, so this tests intent driving locomotion. On
    the estimate the scenario survives only some noise seeds (3 of 8), and a
    different CPU's rounding acts like a different seed, so the result would
    depend on the machine. That robustness is measured by
    ``walking_envelope --seeds`` instead (docs/estimation.md).
    """
    session = scenario_session
    session.state_source = "ground_truth"
    _advance_to(session, 29.0)  # walking in place since 24 s
    status = session.status()
    teleop = status.teleop
    assert teleop is not None and teleop.intent is not None
    assert Intent.WALK in teleop.intent.active and teleop.locomotion_available
    assert status.walking is not None and status.walking.steps_taken >= 4
    assert status.balance_status is BalanceStatus.WALKING
    assert status.drive_source == "operator"
    start = status.state.base_position.copy()
    _advance_to(session, 31.0)
    walked = session.status().state.base_position - start
    assert walked[0] > 0.1  # forward, at about the commanded 0.1 m/s
    while session.simulation.time < 57.0:
        _advance_to(session, session.simulation.time + 1.0)
        assert not session.status().fallen
    final = session.status()  # 5 s after STOP
    assert final.walking is None and final.balance_status is BalanceStatus.STABLE


def test_pointing_draws_a_ray_from_the_pointing_arm(scenario_session: SimulationSession) -> None:
    session = scenario_session
    _advance_to(session, 10.0)  # holding the point
    rays = session.pointing_rays()
    assert len(rays) == 1
    shoulder, hand = rays[0]
    assert hand[0] - shoulder[0] > 0.3  # the robot's right arm reaches forward


@pytest.mark.mediapipe
def test_signer_at_a_desk_has_no_gait(mediapipe_config: AppConfig, media: Path) -> None:
    pipeline = PerceptionPipeline(
        open_pose_source(str(media / "signer_upper_body.mp4"), mediapipe_config),
        mediapipe_config,
        "one_euro",
    )
    frames = []
    try:
        while (result := pipeline.step()) is not None:
            frames.append(result.intent)
    finally:
        pipeline.close()
    locomotion = {Intent.WALK, Intent.RUN, Intent.CROUCH, Intent.STRAFE}
    assert not any(f.active & locomotion for f in frames)
    assert "legs not visible: no gait" in frames[-1].notes


@pytest.mark.mediapipe
def test_squat_clip_is_a_crouch(mediapipe_config: AppConfig, media: Path) -> None:
    pipeline = PerceptionPipeline(
        open_pose_source(str(media / "squat_full_body.mp4"), mediapipe_config),
        mediapipe_config,
        "one_euro",
    )
    crouching, depth = [], []
    try:
        while (result := pipeline.step()) is not None:
            crouching.append(Intent.CROUCH in result.intent.active)
            depth.append(result.intent.crouch_depth)
    finally:
        pipeline.close()
    assert any(crouching) and not crouching[0]
    assert max(depth) > 0.4
    assert not any(math.isnan(d) for d in depth)
