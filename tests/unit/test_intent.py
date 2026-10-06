"""Intent rules on noise-free synthetic operators."""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import pytest

from humanoid_teleop.common.config import AppConfig
from humanoid_teleop.common.types import GaitMode
from humanoid_teleop.motion.intent import Intent, IntentFrame, IntentRecognizer
from humanoid_teleop.motion.normalization import build_skeleton
from humanoid_teleop.perception.synthetic import MOTIONS, SyntheticBodyPose, render_pose
from humanoid_teleop.visualization.ui.intent_format import intent_rows

RATE = 30.0


Motion = Callable[[float], SyntheticBodyPose]


def _run(config: AppConfig, segments: list[tuple[str | Motion, float]]) -> list[IntentFrame]:
    """Feed motions back to back (each from its own t = 0) through skeleton and recognizer."""
    recognizer = IntentRecognizer(config.intent, config.gait, 0.5)
    frames, previous, t = [], None, 0.0
    for motion, seconds in segments:
        body = MOTIONS[motion] if isinstance(motion, str) else motion
        for k in range(round(seconds * RATE)):
            pose = render_pose(body(k / RATE), config.synthetic, t)
            previous = build_skeleton(pose, config.skeleton, 0.5, previous)
            frames.append(recognizer.update(previous, t))
            t += 1.0 / RATE
    return frames


@pytest.mark.parametrize(
    ("motion", "intent"),
    [
        ("look", Intent.LOOK),
        ("point", Intent.POINT),
        ("reach", Intent.REACH),
        ("crouch", Intent.CROUCH),
        ("walk", Intent.WALK),
        ("run", Intent.RUN),
        ("turn", Intent.TURN),
        ("stop", Intent.STOP),
    ],
)
def test_each_motion_is_recognized(config: AppConfig, motion: str, intent: Intent) -> None:
    frames = _run(config, [("idle", 1.5), (motion, 2.5)])
    assert intent in frames[-1].active
    assert all(f.active == frozenset() for f in frames[:40])  # idle start: nothing


def test_idle_and_wave_are_idle(config: AppConfig) -> None:
    for motion in ("idle", "wave", "lean"):
        frames = _run(config, [(motion, 4.0)])
        assert all(f.primary is Intent.IDLE for f in frames), motion


def test_walking_commands_forward_velocity_with_limited_acceleration(config: AppConfig) -> None:
    frames = _run(config, [("idle", 1.0), ("walk", 6.0)])
    speeds = np.array([f.command.forward_velocity for f in frames])
    assert speeds[-1] == pytest.approx(frames[-1].gait.speed, abs=0.03)
    assert frames[-1].command.gait is GaitMode.WALK
    assert np.max(np.diff(speeds)) * RATE <= config.intent.max_acceleration + 1e-9


def test_turning_left_commands_a_positive_yaw_rate(config: AppConfig) -> None:
    final = _run(config, [("idle", 1.0), ("turn", 2.9)])[-1]  # turn's first half: left
    c = config.intent
    expected = c.max_yaw_rate * (35.0 - c.turn.exit) / (c.turn_full_deg - c.turn.exit)
    assert final.command.yaw_rate == pytest.approx(expected, rel=0.03)


def test_strafe_needs_calibration_then_moves_left(config: AppConfig) -> None:
    early = _run(config, [("idle", 0.5)])[-1]
    assert not early.calibrated and "calibrating" in " ".join(early.notes)
    # Starting off to one side: that spot becomes neutral, so it isn't a strafe.
    offset_start = _run(config, [("strafe", 2.5)])[-1]
    assert offset_start.calibrated and Intent.STRAFE not in offset_start.active
    final = _run(config, [("idle", 1.5), ("strafe", 2.9)])[-1]
    assert final.calibrated and Intent.STRAFE in final.active
    # 0.5 m at 2.5 m: 0.8 * 0.5 / 2.5 * 640 = 102 px; the torso is 0.2133 * 480 = 102 px.
    assert final.lateral_offset == pytest.approx(1.0, abs=0.01)
    assert final.command.lateral_velocity == pytest.approx(config.intent.max_lateral_velocity)


def test_crouch_depth_and_gait_suppression(config: AppConfig) -> None:
    final = _run(config, [("idle", 1.0), ("crouch", 2.0)])[-1]
    assert final.crouch_depth == pytest.approx(1.0)  # 100 deg knees > crouch_full_deg
    assert final.command.gait is GaitMode.STAND


def test_stop_zeroes_locomotion_immediately(config: AppConfig) -> None:
    frames = _run(config, [("idle", 1.0), ("walk", 4.0), ("stop", 1.0)])
    walking = frames[round(4.5 * RATE)]
    assert walking.command.forward_velocity > 0.05
    stopped = next(f for f in frames if Intent.STOP in f.active)
    assert stopped.command.forward_velocity == 0.0 and stopped.command.gait is GaitMode.STAND
    assert not ({Intent.POINT, Intent.REACH} & frames[-1].active)  # raised arms aren't a point


def test_pointing_reports_a_direction(config: AppConfig) -> None:
    final = _run(config, [("idle", 1.0), ("point", 2.0)])[-1]
    direction = final.arms["right"].direction
    assert direction is not None
    heading = math.degrees(math.atan2(direction[1], direction[0]))
    assert abs(heading) < 5.0  # straight ahead
    assert final.arms["left"].intent is None


def test_operator_loss_resets_after_timeout(config: AppConfig) -> None:
    recognizer = IntentRecognizer(config.intent, config.gait, 0.5)
    previous = None
    for k in range(60):
        pose = render_pose(MOTIONS["idle"](k / RATE), config.synthetic, k / RATE)
        previous = build_skeleton(pose, config.skeleton, 0.5, previous)
        recognizer.update(previous, k / RATE)
    lost = recognizer.update(None, 2.5)
    assert not lost.observed and lost.calibrated
    later = recognizer.update(None, 2.0 + config.intent.operator_lost_timeout + 0.5)
    assert not later.calibrated


def test_intent_rows_keep_a_fixed_layout(config: AppConfig) -> None:
    frames = _run(config, [("idle", 0.5), ("walk", 3.0)])
    titles = {tuple(r[0] for r in intent_rows(f, False)) for f in (frames[0], frames[-1])}
    titles.add(tuple(r[0] for r in intent_rows(None, False)))
    assert len(titles) == 1


def _turned(degrees: float, knees: float = 0.0) -> Motion:
    """Standing still with the whole body turned from the camera, knees bent ``knees`` deg."""

    def pose(t: float) -> SyntheticBodyPose:
        bend = math.radians(knees)
        return SyntheticBodyPose(
            body_yaw=math.radians(degrees),
            left_hip_flexion=bend / 2,
            right_hip_flexion=bend / 2,
            left_knee_flexion=bend,
            right_knee_flexion=bend,
        )

    return pose


def test_an_operator_facing_away_is_not_turning(config: AppConfig) -> None:
    """Filmed from behind, the body reads as turned ~140 deg: not a steering gesture."""
    final = _run(config, [("idle", 1.5), (_turned(140.0), 2.0)])[-1]
    assert Intent.TURN not in final.active
    assert final.command.yaw_rate == 0.0
    assert "facing away" in " ".join(final.notes)
    # A real turn of the shoulders still steers.
    assert Intent.TURN in _run(config, [("idle", 1.5), (_turned(35.0), 2.0)])[-1].active


def test_crouching_stops_every_locomotion_command(config: AppConfig) -> None:
    final = _run(config, [("idle", 1.5), (_turned(35.0, knees=90.0), 2.0)])[-1]
    assert Intent.CROUCH in final.active and Intent.TURN not in final.active
    assert final.command.yaw_rate == 0.0 and final.command.lateral_velocity == 0.0
