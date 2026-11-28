"""Walking envelope: survival and velocity tracking per walking command.

Each case starts from standing, on an empty floor (no props), and either
drives the robot with a fixed
command (as the keyboard does) or attaches a synthetic operator, whose arms
are teleoperated and whose gait intent drives the legs. A case survives if
the ground-truth fall flag never trips for ``--duration`` seconds. Achieved
velocities are averaged in the robot's heading frame after the start-up
(lowering and the velocity ramp).

``--no-envelope`` widens the envelope so commands are executed as given,
which shows where the configured limits come from.

Run: ``python -m humanoid_teleop.experiments.walking_envelope [--output results.csv]``
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import logging
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from humanoid_teleop.app.perception_pipeline import PerceptionPipeline, open_pose_source
from humanoid_teleop.app.session import SimulationSession
from humanoid_teleop.app.teleop_input import SimClockTeleopInput
from humanoid_teleop.common.config import STATE_SOURCES, AppConfig, EnvelopeConfig, load_config
from humanoid_teleop.common.math import yaw_angle
from humanoid_teleop.common.types import GaitMode, LocomotionCommand
from humanoid_teleop.locomotion.footstep_planner import wrap

WARMUP = 4.0  # s: lowering, first steps and the velocity ramp
SAMPLE = 0.1  # s between velocity samples

COMMANDS = (
    (0.05, 0.0, 0.0),
    (0.1, 0.0, 0.0),
    (0.15, 0.0, 0.0),
    (0.25, 0.0, 0.0),
    (-0.15, 0.0, 0.0),
    (0.0, 0.1, 0.0),
    (0.0, -0.1, 0.0),
    (0.1, 0.05, 0.0),
    (0.0, 0.0, 0.15),
    (0.0, 0.0, 0.3),
    (0.0, 0.0, -0.3),
    (0.1, 0.0, 0.2),
    (0.1, 0.0, -0.3),
    (0.5, 0.3, 1.0),  # far outside: clamped
)
OPERATORS = ("walk", "run", "turn", "strafe", "scenario")
UNLIMITED = EnvelopeConfig(
    forward_max=1.0,
    backward_max=1.0,
    lateral_max=1.0,
    yaw_rate_max=2.0,
    turning_threshold=2.0,
    turning_forward_max=1.0,
)


@dataclass(frozen=True)
class Case:
    name: str
    command: tuple[float, float, float] | None  # None: the operator drives
    operator: str | None  # synthetic motion for the arms (and the gait, if no command)


@dataclass(frozen=True)
class CaseResult:
    case: Case
    survived: bool
    time: float  # s simulated (until the fall, if any)
    steps: int
    executed: tuple[float, float, float] | None  # the command after the envelope, last seen
    achieved: tuple[float, float, float]  # forward, left (m/s), yaw rate (rad/s)


def run_case(config: AppConfig, case: Case, duration: float) -> CaseResult:
    logging.disable(logging.WARNING)
    session = SimulationSession(config)
    if case.operator is not None:
        source = open_pose_source(f"synthetic:{case.operator}", config)
        pipeline = PerceptionPipeline(source, config, "one_euro")
        session.attach_teleop(SimClockTeleopInput(pipeline))
    if case.command is not None:
        session.drive(LocomotionCommand(*case.command, GaitMode.WALK))
    sim = session.simulation
    velocities, yaw_rates = [], []
    steps, executed, survived = 0, None, True
    previous_yaw = yaw_angle(sim.state().base_orientation)
    try:
        while sim.time < duration:
            session.advance(round(SAMPLE / sim.timestep))
            status = session.status()
            if status.fallen:
                survived = False
                break
            heading = yaw_angle(status.state.base_orientation)
            if status.walking is not None:
                steps = max(steps, status.walking.steps_taken)
                cmd = status.walking.command
                executed = (cmd.forward_velocity, cmd.lateral_velocity, cmd.yaw_rate)
            if sim.time > WARMUP:
                c, s = math.cos(heading), math.sin(heading)
                vx, vy = status.state.base_linear_velocity[:2]
                velocities.append((c * vx + s * vy, -s * vx + c * vy))
                yaw_rates.append(wrap(heading - previous_yaw) / SAMPLE)
            previous_yaw = heading
    finally:
        session.close()
    mean = np.mean(velocities, axis=0) if velocities else np.zeros(2)
    yaw_rate = float(np.mean(yaw_rates)) if yaw_rates else 0.0
    return CaseResult(
        case, survived, sim.time, steps, executed, (float(mean[0]), float(mean[1]), yaw_rate)
    )


def _cases(commands: bool, operators: bool) -> list[Case]:
    cases = []
    if commands:
        for command in COMMANDS:
            label = "cmd " + ", ".join(f"{v:+.2f}" for v in command)
            cases.append(Case(label, command, None))
    if operators:
        cases += [Case(f"operator: {motion}", None, motion) for motion in OPERATORS]
    return cases


def _fmt(values: tuple[float, float, float] | None) -> str:
    return "—" if values is None else " / ".join(f"{v:+.2f}" for v in values)


def _seed_sweep(
    config: AppConfig, cases: list[Case], duration: float, seeds: int, workers: int | None
) -> int:
    """Survival per case over sensor-noise seeds: one seed's result can be luck.

    Walking on the estimate is chaotic near its limits, so a different noise
    sequence (or a different CPU's rounding) can turn a survival into a fall.
    """
    configs = [
        dataclasses.replace(config, sensors=dataclasses.replace(config.sensors, seed=seed))
        for seed in range(seeds)
    ]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {
            (case.name, seed): pool.submit(run_case, seeded, case, duration)
            for case in cases
            for seed, seeded in enumerate(configs)
        }
        survived = {key: future.result().survived for key, future in futures.items()}
    print(f"| case | survived (of {seeds} seeds) |")
    print("|---|---|")
    for case in cases:
        print(f"| {case.name} | {sum(survived[case.name, seed] for seed in range(seeds))} |")
    total = sum(survived.values())
    print(f"\n{total}/{len(survived)} case-runs survived {duration:g} s")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path)
    parser.add_argument("--duration", type=float, default=30.0, help="s per case")
    parser.add_argument("--no-envelope", action="store_true", help="execute commands as given")
    parser.add_argument("--commands-only", action="store_true")
    parser.add_argument("--operators-only", action="store_true")
    parser.add_argument("--workers", type=int, help="parallel cases (default: CPU count)")
    parser.add_argument(
        "--state-source",
        choices=STATE_SOURCES,
        help="what the controllers see (default: estimation.state_source)",
    )
    parser.add_argument("--output", type=Path, help="write a CSV of the results")
    parser.add_argument(
        "--seeds",
        type=int,
        default=1,
        help="run every case with sensor-noise seeds 0..N-1 and report survival counts",
    )
    args = parser.parse_args(argv)
    if args.seeds < 1:
        parser.error("--seeds must be at least 1")
    if args.seeds > 1 and args.output:
        parser.error("--output writes single-seed results; drop --seeds")
    logging.disable(logging.WARNING)

    config = load_config(args.config)
    # An empty floor: the props would stop long straight walks.
    config = dataclasses.replace(config, scene=dataclasses.replace(config.scene, props=()))
    if args.state_source:
        estimation = dataclasses.replace(config.estimation, state_source=args.state_source)
        config = dataclasses.replace(config, estimation=estimation)
    if args.no_envelope:
        locomotion = dataclasses.replace(config.locomotion, envelope=UNLIMITED)
        config = dataclasses.replace(config, locomotion=locomotion)
    cases = _cases(not args.operators_only, not args.commands_only)
    if args.seeds > 1:
        return _seed_sweep(config, cases, args.duration, args.seeds, args.workers)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_case, config, case, args.duration) for case in cases]
        results = [future.result() for future in futures]

    print("| case | executed fwd / left / yaw | achieved | survived | steps |")
    print("|---|---|---|---|---|")
    for r in results:
        survived = "yes" if r.survived else f"fell at {r.time:.1f} s"
        print(
            f"| {r.case.name} | {_fmt(r.executed)} | {_fmt(r.achieved)} | {survived} | {r.steps} |"
        )
    print(f"\n{sum(r.survived for r in results)}/{len(results)} cases survived {args.duration:g} s")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                [
                    "case",
                    "survived",
                    "time_s",
                    "steps",
                    "exec_vx",
                    "exec_vy",
                    "exec_wz",
                    "vx",
                    "vy",
                    "wz",
                ]
            )
            for r in results:
                writer.writerow(
                    [r.case.name, r.survived, f"{r.time:.2f}", r.steps]
                    + [f"{v:.3f}" for v in (r.executed or (math.nan,) * 3)]
                    + [f"{v:.3f}" for v in r.achieved]
                )
    return 0


if __name__ == "__main__":
    sys.exit(main())
