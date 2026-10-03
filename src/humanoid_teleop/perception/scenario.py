"""A scripted operator session with ground-truth intent labels.

Segments of synthetic motion, each labelled with the intents a correct
recognizer should report during it. Consecutive segments blend over
``BLEND`` seconds so the operator moves continuously, as a person would.
Used by the intent-accuracy experiment and tests, and playable as the pose
source ``synthetic:scenario``.

Labels are plain strings (the intent names) so this module doesn't depend on
the motion layer it is used to test.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from humanoid_teleop.perception.synthetic import MOTIONS, Motion, SyntheticBodyPose, blend

BLEND = 0.5  # s


@dataclass(frozen=True)
class Segment:
    motion: str
    duration: float
    labels: frozenset[str]


def _segment(motion: str, duration: float, *labels: str) -> Segment:
    return Segment(motion, duration, frozenset(labels))


def _look_left(t: float) -> SyntheticBodyPose:
    del t
    return SyntheticBodyPose(head_yaw=math.radians(40))


def _walk_turning(t: float) -> SyntheticBodyPose:
    walking = MOTIONS["walk"](t)
    return SyntheticBodyPose(**{**vars(walking), "body_yaw": math.radians(30)})


EXTRA_MOTIONS: dict[str, Motion] = {"look_left": _look_left, "walk_turning": _walk_turning}

SEGMENTS: tuple[Segment, ...] = (
    _segment("idle", 3.0),  # stand still: the neutral spot is calibrated here
    _segment("look_left", 3.0, "LOOK"),
    _segment("idle", 2.0),
    _segment("point", 3.0, "POINT"),
    _segment("idle", 2.0),
    _segment("reach", 3.0, "REACH"),
    _segment("idle", 2.0),
    _segment("crouch", 4.0, "CROUCH"),
    _segment("idle", 2.0),
    _segment("walk", 6.0, "WALK"),
    _segment("run", 5.0, "RUN"),
    _segment("walk_turning", 5.0, "WALK", "TURN"),
    _segment("idle", 2.0),
    _segment("turn", 3.0, "TURN"),  # first half of the turn cycle: left
    _segment("idle", 2.0),
    _segment("strafe", 3.0, "STRAFE"),  # first half: left
    _segment("idle", 2.0),
    _segment("stop", 3.0, "STOP"),
    _segment("idle", 2.0),
)
DURATION = sum(segment.duration for segment in SEGMENTS)


def _locate(t: float) -> tuple[int, float]:
    t = t % DURATION
    for index, segment in enumerate(SEGMENTS):
        if t < segment.duration:
            return index, t
        t -= segment.duration
    return len(SEGMENTS) - 1, SEGMENTS[-1].duration


def _motion(name: str) -> Motion:
    return EXTRA_MOTIONS.get(name) or MOTIONS[name]


def scenario_pose(t: float) -> SyntheticBodyPose:
    index, local = _locate(t)
    pose = _motion(SEGMENTS[index].motion)(local)
    if index == 0 or local >= BLEND:
        return pose
    previous = SEGMENTS[index - 1]
    weight = local / BLEND
    smooth = weight * weight * (3.0 - 2.0 * weight)
    return blend(_motion(previous.motion)(previous.duration), pose, smooth)


def scenario_labels(t: float) -> frozenset[str]:
    return SEGMENTS[_locate(t)[0]].labels


def segment_start(t: float) -> float:
    """Start time of the segment containing ``t`` (within the first loop)."""
    _, local = _locate(t)
    return (t % DURATION) - local
