from __future__ import annotations

import math

import pytest

from humanoid_teleop.common.config import TriggerConfig
from humanoid_teleop.motion.triggers import DwellTrigger, HysteresisTrigger, LowPass


def test_dwell_needs_the_condition_to_persist() -> None:
    trigger = DwellTrigger(on_time=0.3, off_time=0.5)
    assert not trigger.update(True, 0.0)
    assert not trigger.update(True, 0.2)
    assert trigger.update(True, 0.3)
    assert trigger.update(False, 0.4)  # still on: off needs 0.5 s
    assert trigger.update(True, 0.6)  # a blip resets the off timer
    assert trigger.update(False, 0.7)
    assert not trigger.update(False, 1.2)


def test_short_blips_never_switch() -> None:
    trigger = DwellTrigger(on_time=0.3, off_time=0.3)
    for k in range(20):
        assert not trigger.update(k % 3 == 0, 0.1 * k)


def test_hysteresis_holds_between_thresholds() -> None:
    trigger = HysteresisTrigger(TriggerConfig(enter=20.0, exit=12.0, on_time=0.0, off_time=0.0))
    assert not trigger.update(15.0, 0.0)  # below enter
    assert trigger.update(21.0, 0.1)
    assert trigger.update(15.0, 0.2)  # above exit: stays on
    assert not trigger.update(11.0, 0.3)
    assert not trigger.update(math.nan, 0.4)  # unobservable counts as off


def test_hysteresis_rejects_inverted_thresholds() -> None:
    with pytest.raises(ValueError):
        HysteresisTrigger(TriggerConfig(enter=10.0, exit=20.0, on_time=0.0, off_time=0.0))


def test_low_pass_step_response_and_nan_reset() -> None:
    low_pass = LowPass(0.1)
    assert low_pass.update(0.0, 0.0) == 0.0
    assert low_pass.update(1.0, 0.1) == pytest.approx(1 - math.exp(-1))
    assert math.isnan(low_pass.update(math.nan, 0.2))
    assert low_pass.update(5.0, 0.3) == 5.0  # restarts from the new value
