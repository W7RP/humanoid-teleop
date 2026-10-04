"""Display rows for operator intent. Pure text, testable without Qt."""

from __future__ import annotations

import math

from humanoid_teleop.common.types import LocomotionCommand
from humanoid_teleop.motion.intent import Intent, IntentFrame

GOOD, WARN, NEUTRAL = "#2a2", "#d90", ""


def _arm(frame: IntentFrame, side: str) -> str:
    arm = frame.arms[side]
    if arm.intent is None or arm.direction is None:
        return "—"
    x, y, z = arm.direction
    # Body frame: x forward, y left, z up. Report where the arm points.
    heading = math.degrees(math.atan2(y, x))
    elevation = math.degrees(math.asin(max(-1.0, min(1.0, z))))
    return f"{arm.intent.value} {heading:+.0f}° / {elevation:+.0f}°"


def intent_rows(
    frame: IntentFrame | None, locomotion_available: bool | None = None
) -> list[tuple[str, str, str]]:
    """(title, text, colour) rows; ``locomotion_available`` None hides that row.

    Always the same titles in the same order: a form updates rows in place,
    so a row that came and went would leave stale text behind.
    """
    if frame is None:
        titles = ("Intent", "Gait", "Locomotion cmd", "Arms L / R", "Crouch", "Neutral spot")
        empty = [(title, "—", NEUTRAL) for title in titles]
        empty[0] = ("Intent", "no operator yet", NEUTRAL)
        if locomotion_available is not None:
            empty.append(("Locomotion", "—", NEUTRAL))
        return [*empty, ("Notes", "—", NEUTRAL)]
    command: LocomotionCommand = frame.command
    gait = frame.gait
    others = sorted(i.value for i in frame.active if i is not frame.primary)
    rows = [
        (
            "Intent",
            frame.primary.value + (f" (+{', '.join(others)})" if others else ""),
            GOOD if frame.primary is not Intent.IDLE else NEUTRAL,
        ),
        (
            "Gait",
            f"{gait.mode.value}  {gait.cadence:.1f} steps/s  phase {gait.phase:.2f}"
            + (f"  {gait.swing_leg} up" if gait.swing_leg else ""),
            NEUTRAL,
        ),
        (
            "Locomotion cmd",
            f"fwd {command.forward_velocity:+.2f} m/s  left {command.lateral_velocity:+.2f} m/s  "
            f"yaw {command.yaw_rate:+.2f} rad/s",
            NEUTRAL,
        ),
        ("Arms L / R", f"{_arm(frame, 'left')}  |  {_arm(frame, 'right')}", NEUTRAL),
        ("Crouch", f"{100 * frame.crouch_depth:.0f} %", NEUTRAL),
        (
            "Neutral spot",
            "calibrated" if frame.calibrated else "calibrating (stand still)",
            NEUTRAL if frame.calibrated else WARN,
        ),
    ]
    if locomotion_available is not None:
        rows.append(
            (
                "Locomotion",
                "executing"
                if locomotion_available
                else "unavailable in this mode: robot holds stance",
                NEUTRAL if locomotion_available else WARN,
            )
        )
    rows.append(("Notes", "; ".join(frame.notes) or "—", WARN if frame.notes else NEUTRAL))
    return rows
