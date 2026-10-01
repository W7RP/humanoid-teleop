"""Per-joint parameters from name-matching rules in the config."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Protocol

import numpy as np

from humanoid_teleop.common.errors import ConfigError
from humanoid_teleop.common.math import FloatArray


class _Rule(Protocol):
    @property
    def match(self) -> str: ...


def match_rules[R: _Rule](rules: Sequence[R], joint_names: Sequence[str], what: str) -> list[R]:
    """For each joint, the first rule whose ``match`` is a substring of its name."""
    matched: list[R] = []
    for name in joint_names:
        rule = next((r for r in rules if r.match in name), None)
        if rule is None:
            raise ConfigError(f"{what}: no rule matches joint {name!r}")
        matched.append(rule)
    return matched


def resolve_joint_values[R: _Rule](
    rules: Sequence[R], joint_names: Sequence[str], value: Callable[[R], float], what: str
) -> FloatArray:
    """Per-joint array of ``value(rule)``; every joint must be matched."""
    return np.array([value(r) for r in match_rules(rules, joint_names, what)])


def apply_overrides[R: _Rule](
    base: FloatArray, rules: Sequence[R], joint_names: Sequence[str], value: Callable[[R], float]
) -> FloatArray:
    """Copy of ``base`` with matched joints replaced; unmatched joints keep their value."""
    result = np.array(base, dtype=np.float64)
    for i, name in enumerate(joint_names):
        rule = next((r for r in rules if r.match in name), None)
        if rule is not None:
            result[i] = value(rule)
    return result
