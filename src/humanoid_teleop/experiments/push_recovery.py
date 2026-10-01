"""Push recovery: the largest push each controller survives, per direction.

A trial resets the robot into the standing posture, lets it settle, applies
one horizontal push (constant force for ``disturbance.duration``) to the
configured body, then watches for ``observe`` seconds. The robot survives if
the ground-truth fall flag never trips. Bisection on the force finds the
threshold to within ``tolerance`` newtons.

Run: ``python -m humanoid_teleop.experiments.push_recovery [--output results.csv]``
"""

from __future__ import annotations

import argparse
import csv
import logging
import sys
from dataclasses import dataclass
from pathlib import Path

from humanoid_teleop.app.session import PushDirection, SimulationSession
from humanoid_teleop.common.config import load_config

SETTLE_TIME = 1.0  # s before the push
OBSERVE_TIME = 4.0  # s after the push


@dataclass(frozen=True)
class TrialResult:
    mode: str
    direction: PushDirection
    force: float
    survived: bool
    recovery_time: float | None  # s from push to STABLE again, if it happened


def run_trial(
    session: SimulationSession, mode: str, direction: PushDirection, force: float
) -> TrialResult:
    session.mode = mode
    session.reset()
    sim = session.simulation
    session.advance(round(SETTLE_TIME / sim.timestep))
    session.push(direction, force)
    survived = True
    for _ in range(round(OBSERVE_TIME / sim.timestep / 10)):
        session.advance(10)
        if session.status().fallen:
            survived = False
            break
    status = session.status()
    recovery = status.last_recovery_time if survived else None
    return TrialResult(mode, direction, force, survived, recovery)


def max_survivable_force(
    session: SimulationSession,
    mode: str,
    direction: PushDirection,
    upper: float,
    tolerance: float,
) -> float:
    """Largest force (N) in [0, upper] that the robot survives, by bisection."""
    low, high = 0.0, upper
    if run_trial(session, mode, direction, high).survived:
        return high
    while high - low > tolerance:
        middle = (low + high) / 2
        if run_trial(session, mode, direction, middle).survived:
            low = middle
        else:
            high = middle
    return low


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path)
    parser.add_argument("--modes", default="posture,balance")
    parser.add_argument("--upper", type=float, default=600.0, help="largest force tried (N)")
    parser.add_argument("--tolerance", type=float, default=5.0, help="bisection tolerance (N)")
    parser.add_argument("--output", type=Path, help="write a CSV of the thresholds")
    args = parser.parse_args(argv)
    logging.disable(logging.WARNING)  # trials are chatty (falls are expected); results print below

    config = load_config(args.config)
    session = SimulationSession(config)
    duration = config.disturbance.duration
    rows = []
    print("| controller | direction | max force (N) | impulse (N s) |")
    print("|---|---|---|---|")
    for mode in args.modes.split(","):
        for direction in PushDirection:
            force = max_survivable_force(session, mode, direction, args.upper, args.tolerance)
            rows.append((mode, direction.value, force, force * duration))
            print(f"| {mode} | {direction.value} | {force:.0f} | {force * duration:.1f} |")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["mode", "direction", "max_force_n", "impulse_ns"])
            writer.writerows(rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
