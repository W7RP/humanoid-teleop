from __future__ import annotations

import numpy as np
import pytest

from humanoid_teleop.common.config import JointRule
from humanoid_teleop.common.errors import ConfigError
from humanoid_teleop.common.joint_rules import apply_overrides, resolve_joint_values

NAMES = ("left_hip_roll_joint", "left_hip_pitch_joint", "left_knee_joint")


def test_first_matching_rule_wins() -> None:
    rules = (JointRule("hip_roll", 1.0), JointRule("hip", 2.0), JointRule("", 3.0))
    values = resolve_joint_values(rules, NAMES, lambda r: r.value, "test")
    np.testing.assert_array_equal(values, [1.0, 2.0, 3.0])


def test_unmatched_joint_is_an_error() -> None:
    with pytest.raises(ConfigError, match="left_knee_joint"):
        resolve_joint_values((JointRule("hip", 1.0),), NAMES, lambda r: r.value, "test")


def test_overrides_keep_unmatched_values() -> None:
    result = apply_overrides(
        np.array([0.1, 0.2, 0.3]), (JointRule("knee", 0.9),), NAMES, lambda r: r.value
    )
    np.testing.assert_array_equal(result, [0.1, 0.2, 0.9])
