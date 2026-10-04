from __future__ import annotations

from humanoid_teleop.common.config import EnvelopeConfig
from humanoid_teleop.common.types import GaitMode
from humanoid_teleop.visualization.ui.drive_keys import drive_command

ENVELOPE = EnvelopeConfig(
    forward_max=0.15,
    backward_max=0.1,
    lateral_max=0.08,
    yaw_rate_max=0.3,
    turning_threshold=0.05,
    turning_forward_max=0.1,
)


def test_no_drive_keys_release_the_drive() -> None:
    assert drive_command(frozenset(), ENVELOPE) is None
    assert drive_command(frozenset("XZ"), ENVELOPE) is None


def test_each_key_asks_for_its_envelope_limit() -> None:
    forward = drive_command(frozenset("W"), ENVELOPE)
    assert forward is not None and forward.forward_velocity == 0.15
    assert forward.gait is GaitMode.WALK
    back = drive_command(frozenset("S"), ENVELOPE)
    assert back is not None and back.forward_velocity == -0.1
    left_turn = drive_command(frozenset("AQ"), ENVELOPE)
    assert left_turn is not None
    assert (left_turn.lateral_velocity, left_turn.yaw_rate) == (0.08, 0.3)
    right = drive_command(frozenset("DE"), ENVELOPE)
    assert right is not None and (right.lateral_velocity, right.yaw_rate) == (-0.08, -0.3)


def test_opposite_keys_cancel() -> None:
    command = drive_command(frozenset("WSAD"), ENVELOPE)
    assert command is not None
    assert (command.forward_velocity, command.lateral_velocity, command.yaw_rate) == (0, 0, 0)
