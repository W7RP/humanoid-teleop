"""Estimation accuracy: the sensor-based estimate against ground truth.

Each case stands the robot for 2 s (the estimator learns the yaw-rate bias),
then walks a fixed command or takes a push, for ``--duration`` seconds in
all. The controllers run on the estimate (closed loop), at each sensor noise
scale, and the same case is repeated on ground truth for reference. Errors
are sampled every 50 ms:

- tilt: angle between the true and estimated body z axes (RMS)
- heading: largest yaw error
- drift: final horizontal position error
- COM velocity: RMS error of the COM velocity, which feeds the capture point
- contact: share of samples where both feet's contact flags match the truth

Run: ``python -m humanoid_teleop.experiments.estimation_accuracy [--output results.csv]``
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import logging
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from humanoid_teleop.app.session import PushDirection, SimulationSession
from humanoid_teleop.common.config import AppConfig, StateSource, load_config
from humanoid_teleop.common.types import GaitMode, LocomotionCommand

STAND = 2.0  # s before the command or push
SAMPLE = 0.05  # s
PUSH_FORCE = 40.0  # N, 100 ms on the torso

CASES: dict[str, tuple[float, float, float] | None] = {
    "standing": None,
    "push 40 N forward": None,
    "forward 0.15": (0.15, 0.0, 0.0),
    "forward 0.25": (0.25, 0.0, 0.0),
    "backward 0.15": (-0.15, 0.0, 0.0),
    "sideways 0.1": (0.0, 0.1, 0.0),
    "turn 0.2": (0.0, 0.0, 0.2),
    "walk + turn": (0.1, 0.0, 0.2),
}


@dataclass(frozen=True)
class Result:
    case: str
    source: StateSource
    noise: float
    survived: bool
    time: float
    tilt_deg: float
    heading_deg: float
    drift_m: float
    com_velocity: float
    contact: float


def run_case(
    config: AppConfig, case: str, source: StateSource, noise: float, duration: float
) -> Result:
    logging.disable(logging.WARNING)
    estimation = dataclasses.replace(config.estimation, state_source=source)
    sensors = dataclasses.replace(config.sensors, noise_scale=noise)
    session = SimulationSession(dataclasses.replace(config, estimation=estimation, sensors=sensors))
    sim = session.simulation
    session.advance(round(STAND / sim.timestep))
    command = CASES[case]
    if command is not None:
        session.drive(LocomotionCommand(*command, GaitMode.WALK))
    elif case.startswith("push"):
        session.push(PushDirection.FORWARD, PUSH_FORCE)
    tilt, heading, velocity, contact = [], [], [], []
    survived = True
    while sim.time < duration:
        session.advance(round(SAMPLE / sim.timestep))
        status = session.status()
        if status.fallen:
            survived = False
            break
        est = status.estimation
        assert est is not None
        tilt.append(est.tilt_error_deg)
        heading.append(abs(est.heading_error_deg))
        velocity.append(est.velocity_error)
        contact.append(est.contacts == est.true_contacts)
    final = session.status().estimation
    session.close()
    drift = float(np.linalg.norm(final.position_error[:2])) if final is not None else float("nan")
    return Result(
        case,
        source,
        noise,
        survived,
        sim.time,
        float(np.sqrt(np.mean(np.square(tilt)))) if tilt else float("nan"),
        max(heading, default=float("nan")),
        drift,
        float(np.sqrt(np.mean(np.square(velocity)))) if velocity else float("nan"),
        float(np.mean(contact)) if contact else float("nan"),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path)
    parser.add_argument(
        "--duration", type=float, default=22.0, help="s per case, standing included"
    )
    parser.add_argument("--noise", default="0,1,3", help="sensor noise scales")
    parser.add_argument("--workers", type=int)
    parser.add_argument("--output", type=Path, help="write a CSV of the results")
    args = parser.parse_args(argv)
    logging.disable(logging.WARNING)
    config = load_config(args.config)
    noises = [float(n) for n in args.noise.split(",")]
    jobs: list[tuple[str, StateSource, float]] = [
        (case, "estimated", noise) for noise in noises for case in CASES
    ]
    jobs += [(case, "ground_truth", 1.0) for case in CASES]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_case, config, c, s, n, args.duration) for c, s, n in jobs]
        results = [f.result() for f in futures]

    print(
        "| case | controllers see | noise | tilt RMS (deg) | heading max (deg) | drift (m) "
        "| COM vel RMS (m/s) | contact match | survived |"
    )
    print("|---|---|---|---|---|---|---|---|---|")
    for r in results:
        source = "estimate" if r.source == "estimated" else "ground truth"
        survived = "yes" if r.survived else f"fell at {r.time:.1f} s"
        print(
            f"| {r.case} | {source} | {r.noise:g}x | {r.tilt_deg:.2f} | {r.heading_deg:.2f} | "
            f"{r.drift_m:.3f} | {r.com_velocity:.3f} | {100 * r.contact:.0f} % | {survived} |"
        )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow([field.name for field in dataclasses.fields(Result)])
            writer.writerows(dataclasses.astuple(r) for r in results)
    return 0


if __name__ == "__main__":
    sys.exit(main())
