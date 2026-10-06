"""Intent recognition: what the operator means, not where their joints are.

Each intent is an explicit, debounced rule over the normalized skeleton
(``motion/triggers.py``), so its decisions can be read and traced in a log:

| Intent | Rule (all thresholds in ``intent`` config) |
|---|---|
| LOOK   | head turned relative to the torso: |head yaw| > 20 deg |
| POINT  | an arm straight (elbow < 25 deg), raised above 50 deg and held still |
| REACH  | a hand well in front of its shoulder, elbow not folded, not POINT |
| CROUCH | both knees bent: the smaller knee flexion > 35 deg |
| WALK / RUN | stepping in place, from the gait detector (cadence decides RUN) |
| TURN   | shoulders turned away from the camera: |body yaw| > 15 deg |
| STRAFE | stepped sideways out of the calibrated neutral spot |
| STOP   | both wrists above the head: halts every locomotion command |
| IDLE   | none of the above |

Intents are not mutually exclusive (look while pointing, turn while
walking). ``primary`` picks one for display by priority.

The recognizer also produces the operator's ``LocomotionCommand`` (forward
from gait cadence, lateral from strafe offset, yaw rate from body yaw),
acceleration-limited so that a detection edge never becomes a velocity step,
and the crouch depth used to lower the robot.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from enum import StrEnum

import numpy as np

from humanoid_teleop.common.config import GaitConfig, IntentConfig
from humanoid_teleop.common.math import FloatArray
from humanoid_teleop.common.types import GaitMode, LocomotionCommand
from humanoid_teleop.motion.gait import GaitDetector, GaitEstimate
from humanoid_teleop.motion.human_skeleton import HumanSkeleton
from humanoid_teleop.motion.triggers import DwellTrigger, HysteresisTrigger, LowPass
from humanoid_teleop.perception.pose_types import Landmark, side_landmark


class Intent(StrEnum):
    IDLE = "IDLE"
    LOOK = "LOOK"
    REACH = "REACH"
    POINT = "POINT"
    WALK = "WALK"
    RUN = "RUN"
    TURN = "TURN"
    STRAFE = "STRAFE"
    CROUCH = "CROUCH"
    STOP = "STOP"


# Highest first: what the display shows when several intents are active.
PRIORITY = (
    Intent.STOP,
    Intent.RUN,
    Intent.WALK,
    Intent.TURN,
    Intent.STRAFE,
    Intent.CROUCH,
    Intent.POINT,
    Intent.REACH,
    Intent.LOOK,
)

SIDES = ("left", "right")


@dataclass(frozen=True)
class ArmIntent:
    intent: Intent | None  # POINT, REACH or None
    direction: FloatArray | None  # unit shoulder -> hand, body frame (when pointing/reaching)


@dataclass(frozen=True)
class IntentFrame:
    timestamp: float
    observed: bool  # an operator skeleton was available
    active: frozenset[Intent]
    primary: Intent
    arms: dict[str, ArmIntent]
    look_yaw: float  # rad, head yaw (NaN if unobserved)
    crouch_depth: float  # 0 standing .. 1 full crouch
    gait: GaitEstimate
    calibrated: bool  # the strafe neutral spot is known
    lateral_offset: float  # torso lengths to the person's left of neutral (NaN if unknown)
    command: LocomotionCommand
    notes: tuple[str, ...] = field(default=())  # why something is off, for display


def _ramp(current: float, target: float, max_rate: float, dt: float) -> float:
    step = max_rate * dt
    return current + max(-step, min(step, target - current))


def _scale(value: float, start: float, full: float) -> float:
    """0 at ``start``, 1 at ``full`` and beyond (in magnitude), sign kept."""
    magnitude = (abs(value) - start) / (full - start)
    return math.copysign(max(0.0, min(1.0, magnitude)), value)


def _combine(
    *,
    stop: bool,
    crouch: bool,
    gait: GaitMode,
    turn: bool,
    strafe: bool,
    look: bool,
    arms: dict[str, ArmIntent],
) -> set[Intent]:
    """The active set. STOP and crouching override all locomotion: a crouching
    operator isn't asking to move, and the robot can't crouch while it steps."""
    active = {arm.intent for arm in arms.values() if arm.intent is not None}
    still = stop or crouch
    flags = {
        Intent.STOP: stop,
        Intent.WALK: gait is GaitMode.WALK and not still,
        Intent.RUN: gait is GaitMode.RUN and not still,
        Intent.TURN: turn and not still,
        Intent.STRAFE: strafe and not still,
        Intent.CROUCH: crouch,
        Intent.LOOK: look,
    }
    return active | {intent for intent, on in flags.items() if on}


class IntentRecognizer:
    def __init__(self, config: IntentConfig, gait: GaitConfig, landmark_threshold: float) -> None:
        self._c = config
        self._threshold = landmark_threshold
        self._gait = GaitDetector(gait)
        self._look = HysteresisTrigger(config.look)
        self._turn = HysteresisTrigger(config.turn)
        self._strafe = HysteresisTrigger(config.strafe)
        self._crouch = HysteresisTrigger(config.crouch)
        self._stop = DwellTrigger(config.stop_on_time, config.stop_off_time)
        self._point = {s: DwellTrigger(config.point.on_time, config.point.off_time) for s in SIDES}
        self._reach = {s: DwellTrigger(config.reach.on_time, config.reach.off_time) for s in SIDES}
        tau = config.feature_time_constant
        self._smooth = {name: LowPass(tau) for name in ("head_yaw", "body_yaw", "knees", "offset")}
        self._hand_history: dict[str, deque[tuple[float, FloatArray]]] = {s: deque() for s in SIDES}
        self._gait_signal = {side: LowPass(gait.signal_time_constant) for side in SIDES}
        self._neutral: float | None = None
        self._calibration: list[float] = []
        self._calibration_start: float | None = None
        self._last_seen = -math.inf
        self._time: float | None = None
        self._command = LocomotionCommand.stand()

    def reset(self) -> None:
        for trigger in (self._look, self._turn, self._strafe, self._crouch, self._stop):
            trigger.reset()
        for triggers in (self._point, self._reach):
            for trigger in triggers.values():
                trigger.reset()
        self._gait.reset()
        for low_pass in (*self._smooth.values(), *self._gait_signal.values()):
            low_pass.reset()
        for history in self._hand_history.values():
            history.clear()
        self.recenter()
        self._time = None
        self._command = LocomotionCommand.stand()

    def recenter(self) -> None:
        """Forget the strafe neutral spot; it is re-learned from the next still stance."""
        self._neutral = None
        self._calibration = []
        self._calibration_start = None

    def update(self, skeleton: HumanSkeleton | None, time: float) -> IntentFrame:
        dt = 0.0 if self._time is None else max(0.0, time - self._time)
        self._time = time
        if skeleton is None:
            return self._unobserved(time, dt)
        self._last_seen = time
        a = skeleton.angles
        c = self._c

        hands_up = self._hands_up(skeleton)
        stop = self._stop.update(hands_up, time)
        smooth = self._smooth
        head_yaw = smooth["head_yaw"].update(a.head_yaw, time)
        body_yaw = smooth["body_yaw"].update(a.body_yaw, time)
        look = self._look.update(abs(math.degrees(head_yaw)), time)
        knees = smooth["knees"].update(min(a.left_knee_flexion, a.right_knee_flexion), time)
        crouch = self._crouch.update(math.degrees(knees), time)
        crouch_depth = (
            max(0.0, _scale(math.degrees(knees), c.crouch.exit, c.crouch_full_deg))
            if crouch
            else 0.0
        )
        gait = self._gait.update(
            time,
            self._gait_signal["left"].update(a.left_hip_flexion, time),
            self._gait_signal["right"].update(a.right_hip_flexion, time),
            a.torso_pitch,
        )
        # Turning is a twist of the shoulders. Far beyond that the operator is
        # side-on or has their back to the camera (a video filmed from behind
        # read as a 140 deg turn and spun the robot): not a command.
        yaw_deg = abs(math.degrees(body_yaw))
        facing_away = yaw_deg > c.turn_max_deg
        turn = self._turn.update(0.0 if facing_away else yaw_deg, time)
        offset = smooth["offset"].update(self._lateral_offset(skeleton), time)
        strafe = self._strafe.update(abs(offset), time)
        # Arms raised for STOP are a gesture, not a point.
        arms = {side: self._arm(skeleton, side, time, suppress=hands_up) for side in SIDES}

        active = _combine(
            stop=stop,
            crouch=crouch,
            gait=gait.mode,
            turn=turn,
            strafe=strafe,
            look=look,
            arms=arms,
        )

        self._calibrate(
            skeleton, time, still=not (active - {Intent.LOOK, Intent.POINT, Intent.REACH})
        )
        target = LocomotionCommand(
            forward_velocity=gait.speed if (Intent.WALK in active or Intent.RUN in active) else 0.0,
            lateral_velocity=(
                c.max_lateral_velocity * _scale(offset, c.strafe.exit, c.strafe_full)
                if Intent.STRAFE in active
                else 0.0
            ),
            yaw_rate=(
                c.max_yaw_rate * _scale(math.degrees(body_yaw), c.turn.exit, c.turn_full_deg)
                if Intent.TURN in active
                else 0.0
            ),
            gait=GaitMode.STAND if stop or crouch else gait.mode,
        )
        notes = []
        if facing_away:
            notes.append(f"facing away from the camera ({yaw_deg:.0f} deg): turning ignored")
        if not gait.observable:
            notes.append("legs not visible: no gait")
        if self._neutral is None:
            notes.append("calibrating neutral spot: stand still")
        return IntentFrame(
            timestamp=time,
            observed=True,
            active=frozenset(active),
            primary=next((i for i in PRIORITY if i in active), Intent.IDLE),
            arms=arms,
            look_yaw=head_yaw,
            crouch_depth=crouch_depth,
            gait=gait,
            calibrated=self._neutral is not None,
            lateral_offset=offset,
            command=self._limit(target, dt, hard_stop=stop),
            notes=tuple(notes),
        )

    def _unobserved(self, time: float, dt: float) -> IntentFrame:
        if time - self._last_seen > self._c.operator_lost_timeout:
            self.reset()
            self._time = time
        gait = self._gait.update(time, math.nan, math.nan, math.nan)
        return IntentFrame(
            timestamp=time,
            observed=False,
            active=frozenset(),
            primary=Intent.IDLE,
            arms={side: ArmIntent(None, None) for side in SIDES},
            look_yaw=math.nan,
            crouch_depth=0.0,
            gait=gait,
            calibrated=self._neutral is not None,
            lateral_offset=math.nan,
            command=self._limit(LocomotionCommand.stand(), dt, hard_stop=False),
            notes=("no operator",),
        )

    def _limit(self, target: LocomotionCommand, dt: float, hard_stop: bool) -> LocomotionCommand:
        """Acceleration-limit the command; STOP zeroes it at once."""
        if hard_stop:
            self._command = LocomotionCommand.stand()
            return self._command
        previous = self._command
        c = self._c
        self._command = LocomotionCommand(
            forward_velocity=_ramp(
                previous.forward_velocity, target.forward_velocity, c.max_acceleration, dt
            ),
            lateral_velocity=_ramp(
                previous.lateral_velocity, target.lateral_velocity, c.max_acceleration, dt
            ),
            yaw_rate=_ramp(previous.yaw_rate, target.yaw_rate, c.max_yaw_acceleration, dt),
            gait=target.gait,
        )
        return self._command

    def _trusted(self, skeleton: HumanSkeleton, *landmarks: Landmark) -> bool:
        return all(skeleton.confidence[lm] >= self._threshold for lm in landmarks)

    def _hands_up(self, skeleton: HumanSkeleton) -> bool:
        wrists = (Landmark.LEFT_WRIST, Landmark.RIGHT_WRIST)
        if not self._trusted(skeleton, Landmark.NOSE, *wrists):
            return False
        nose = skeleton.position(Landmark.NOSE)[2]
        return all(skeleton.position(w)[2] > nose for w in wrists)

    def _arm(self, skeleton: HumanSkeleton, side: str, time: float, suppress: bool) -> ArmIntent:
        a = skeleton.angles
        shoulder_lm = side_landmark(side, "SHOULDER")
        elbow_lm = side_landmark(side, "ELBOW")
        wrist_lm = side_landmark(side, "WRIST")
        visible = self._trusted(skeleton, shoulder_lm, elbow_lm, wrist_lm) and not suppress
        elevation = math.degrees(getattr(a, f"{side}_shoulder_elevation"))
        elbow = math.degrees(getattr(a, f"{side}_elbow_flexion"))
        shoulder = skeleton.position(shoulder_lm)
        wrist = skeleton.position(wrist_lm)
        length = float(
            np.linalg.norm(skeleton.position(elbow_lm) - shoulder)
            + np.linalg.norm(wrist - skeleton.position(elbow_lm))
        )
        reach_vector = wrist - shoulder
        forward = float(reach_vector[0]) / length if length > 0.0 else math.nan
        speed = self._hand_speed(side, wrist, time, visible)
        p, r = self._c.point, self._c.reach
        pointing = (
            visible
            and elbow < p.max_elbow_deg
            and elevation > p.min_elevation_deg
            and speed < p.max_hand_speed  # False for NaN (no velocity yet)
        )
        reaching = (
            visible
            and forward > r.min_forward
            and r.min_elevation_deg < elevation < r.max_elevation_deg
            and elbow < r.max_elbow_deg
        )
        point = self._point[side].update(pointing, time)
        reach = self._reach[side].update(reaching, time)
        intent = Intent.POINT if point else (Intent.REACH if reach else None)
        direction = reach_vector / np.linalg.norm(reach_vector) if intent is not None else None
        return ArmIntent(intent, direction)

    def _hand_speed(self, side: str, wrist: FloatArray, time: float, visible: bool) -> float:
        """Wrist displacement over the stillness window / its duration (NaN until filled)."""
        history = self._hand_history[side]
        if not visible:
            history.clear()
            return math.nan
        history.append((time, wrist.copy()))
        window = self._c.point.stillness_window
        while len(history) > 1 and time - history[1][0] >= window:
            history.popleft()
        start_time, start = history[0]
        if time - start_time < window:
            return math.nan
        return float(np.linalg.norm(wrist - start)) / (time - start_time)

    def _image_x(self, skeleton: HumanSkeleton) -> float:
        """Hip-midpoint x in torso lengths (image right = the person's left)."""
        width, height = skeleton.image_size
        torso_pixels = skeleton.torso_image_length * height
        if torso_pixels <= 0.0:
            return math.nan
        return float(skeleton.root_image[0]) * width / torso_pixels

    def _lateral_offset(self, skeleton: HumanSkeleton) -> float:
        if self._neutral is None:
            return math.nan
        return self._image_x(skeleton) - self._neutral

    def _calibrate(self, skeleton: HumanSkeleton, time: float, still: bool) -> None:
        """Learn the neutral spot from ``calibration_time`` of standing still."""
        if self._neutral is not None:
            return
        x = self._image_x(skeleton)
        if not still or math.isnan(x):
            self._calibration = []
            self._calibration_start = None
            return
        if self._calibration_start is None:
            self._calibration_start = time
        self._calibration.append(x)
        if time - self._calibration_start >= self._c.calibration_time:
            self._neutral = float(np.median(self._calibration))
