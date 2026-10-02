"""Turns a SessionStatus into display rows. Pure text, testable without Qt."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from humanoid_teleop.app.session import SessionStatus
from humanoid_teleop.common.math import FloatArray
from humanoid_teleop.control.balance import BalanceStatus

GOOD, WARN, BAD, NEUTRAL = "#2a2", "#d90", "#d33", ""

_STATUS_COLOR = {
    BalanceStatus.STABLE: GOOD,
    BalanceStatus.RECOVERING: WARN,
    BalanceStatus.FALLING: BAD,
    BalanceStatus.FALLEN: BAD,
}


@dataclass(frozen=True)
class Row:
    key: str
    title: str
    text: str
    color: str = NEUTRAL


def _mm(value: float) -> str:
    return f"{1000 * value:6.0f} mm" if math.isfinite(value) else "—"


def _norm_mm(vector: FloatArray | None) -> str:
    return "—" if vector is None else _mm(float(np.linalg.norm(vector)))


def status_rows(status: SessionStatus) -> list[Row]:
    state = status.state
    left, right = state.feet
    rows = [
        Row("state", "State", "RUNNING" if status.running else "PAUSED"),
        Row("mode", "Controller", status.mode),
        Row("sim_time", "Sim time", f"{status.sim_time:8.3f} s"),
        Row("rtf", "Real-time factor", f"{status.real_time_factor:5.2f}"),
        Row("base_height", "Base height", f"{status.base_height:6.3f} m"),
        Row("tilt", "Base tilt", f"{status.base_tilt_deg:6.1f} deg"),
        Row("ground_force", "Ground force (z)", f"{status.ground_force_n:7.1f} N"),
        Row(
            "feet",
            "Feet L / R",
            f"{left.normal_force:4.0f} / {right.normal_force:4.0f} N",
            GOOD if left.in_contact and right.in_contact else WARN,
        ),
        Row(
            "torque",
            "Peak torque use",
            f"{100 * status.torque_usage:5.0f} %",
            BAD if status.torque_usage > 0.99 else NEUTRAL,
        ),
        Row(
            "posture",
            "Posture",
            "FALLEN" if status.fallen else "UPRIGHT",
            BAD if status.fallen else GOOD,
        ),
    ]
    balance = status.balance
    balance_status = status.balance_status
    rows.append(
        Row(
            "balance",
            "Balance",
            "—" if balance_status is None else balance_status.value,
            NEUTRAL if balance_status is None else _STATUS_COLOR[balance_status],
        )
    )
    margin = math.nan if balance is None else balance.stability_margin
    rows += [
        Row("com_error", "COM error", _norm_mm(None if balance is None else balance.com_error)),
        Row("dcm_error", "DCM error", _norm_mm(None if balance is None else balance.dcm_error)),
        Row("margin", "Stability margin", _mm(margin), BAD if margin < 0.0 else NEUTRAL),
    ]
    cop = status.cop
    if cop is None:
        rows.append(Row("cop", "CoP command", "none (mode has no CoP control)"))
    else:
        rows.append(
            Row(
                "cop",
                "CoP command",
                "SATURATED" if cop.saturated else "within support",
                WARN if cop.saturated else NEUTRAL,
            )
        )
    recovery = status.last_recovery_time
    rows.append(Row("recovery", "Last recovery", "—" if recovery is None else f"{recovery:5.2f} s"))
    return rows + teleop_rows(status)


def _side_mm(values: dict[str, float]) -> str:
    left = values.get("left", math.nan)
    right = values.get("right", math.nan)
    return f"{_mm(left).strip()} / {_mm(right).strip()}"


def teleop_rows(status: SessionStatus) -> list[Row]:
    """Rows only when a pose source is attached (the set is then fixed)."""
    teleop = status.teleop
    if teleop is None:
        return []
    if not teleop.enabled:
        state, color = "OFF", NEUTRAL
    elif teleop.active:
        state, color = "DRIVING", GOOD
    else:
        state, color = "NO POSE", WARN
    ik: dict[str, float] = {}
    if teleop.result is not None:
        ik = {side: arm.ik.errors[0] for side, arm in teleop.result.arms.items()}
    return [
        Row("teleop", "Teleop", state, color),
        Row("teleop_hand", "Hand error L / R", _side_mm(teleop.hand_errors)),
        Row("teleop_ik", "IK residual L / R", _side_mm(ik)),
    ]
