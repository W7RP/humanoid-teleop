"""Keyboard driving: held keys to a walking command. Pure, testable without Qt.

W/S forward and back, A/D sideways, Q/E turn left and right. Each key asks
for the envelope's limit in its direction; opposite keys cancel. The walking
controller's own envelope clamp then applies (no strafing while turning).
"""

from __future__ import annotations

from humanoid_teleop.common.config import EnvelopeConfig
from humanoid_teleop.common.types import GaitMode, LocomotionCommand

DRIVE_KEYS = frozenset("WASDQE")
DRIVE_HELP = "Drive: W/S forward/back, A/D sideways, Q/E turn (click the view first)"


def drive_command(held: frozenset[str], envelope: EnvelopeConfig) -> LocomotionCommand | None:
    """The command for the held keys, or None when no drive key is held."""
    held = held & DRIVE_KEYS
    if not held:
        return None

    def axis(positive: str, negative: str) -> int:
        return int(positive in held) - int(negative in held)

    forward = axis("W", "S")
    speed = envelope.forward_max if forward > 0 else envelope.backward_max
    return LocomotionCommand(
        forward * speed,
        axis("A", "D") * envelope.lateral_max,
        axis("Q", "E") * envelope.yaw_rate_max,
        GaitMode.WALK,
    )
