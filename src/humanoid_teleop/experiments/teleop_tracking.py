"""Teleoperation tracking: how closely the robot's hands follow the operator's.

Each synthetic motion drives the robot for a fixed time with poses stepped in
simulated time (deterministic). After a settling second, every 40 ms the
experiment records:

* hand error: robot hand (forward kinematics of the measured joints) vs the
  retargeted goal, in the torso frame; this includes IK residual, controller
  lag and anything physical such as contact
* IK residual: what the solver itself left over
* self-contacts between an arm and another robot body
* whether the robot fell

Run: ``python -m humanoid_teleop.experiments.teleop_tracking [--motions arms,walk]``
"""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from humanoid_teleop.app.perception_pipeline import PerceptionPipeline, open_pose_source
from humanoid_teleop.app.session import SimulationSession
from humanoid_teleop.app.teleop_input import SimClockTeleopInput
from humanoid_teleop.common.config import AppConfig, load_config

SETTLE = 1.0  # s before measuring
DURATION = 6.0  # s measured
SAMPLE_STEPS = 20  # physics steps between samples (40 ms)
MOTIONS = ("arms", "wave", "look", "lean", "squat", "walk")


@dataclass(frozen=True)
class TrackingResult:
    motion: str
    hand_median_mm: float
    hand_p90_mm: float
    ik_median_mm: float
    arm_contacts: int
    fell: bool


def _arm_contacts(session: SimulationSession) -> int:
    model, data = session.simulation.model, session.simulation.data
    count = 0
    for contact in data.contact[: data.ncon]:
        names = [
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[g]) or ""
            for g in (contact.geom1, contact.geom2)
        ]
        if all(names) and any(p in n for n in names for p in ("shoulder", "elbow", "wrist")):
            count += 1
    return count


def measure(config: AppConfig, motion: str) -> TrackingResult:
    session = SimulationSession(config)
    pipeline = PerceptionPipeline(open_pose_source(f"synthetic:{motion}", config), config, "none")
    session.attach_teleop(SimClockTeleopInput(pipeline))
    hand: list[float] = []
    ik: list[float] = []
    contacts = 0
    fell = False
    try:
        session.advance(round(SETTLE / session.simulation.timestep))
        samples = round(DURATION / (SAMPLE_STEPS * session.simulation.timestep))
        for _ in range(samples):
            session.advance(SAMPLE_STEPS)
            status = session.status()
            fell = fell or status.fallen
            contacts += _arm_contacts(session)
            teleop = status.teleop
            if teleop is None or teleop.result is None:
                continue
            hand.extend(teleop.hand_errors.values())
            ik.extend(arm.ik.errors[0] for arm in teleop.result.arms.values())
    finally:
        session.close()
    return TrackingResult(
        motion=motion,
        hand_median_mm=1000 * float(np.median(hand)),
        hand_p90_mm=1000 * float(np.percentile(hand, 90)),
        ik_median_mm=1000 * float(np.median(ik)),
        arm_contacts=contacts,
        fell=fell,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path)
    parser.add_argument("--motions", default=",".join(MOTIONS))
    args = parser.parse_args(argv)
    logging.disable(logging.WARNING)
    config = load_config(args.config)
    print(
        "| motion | hand error median / p90 (mm) | IK residual median (mm) | arm contacts | fell |"
    )
    print("|---|---|---|---|---|")
    for motion in args.motions.split(","):
        r = measure(config, motion)
        print(
            f"| {r.motion} | {r.hand_median_mm:.0f} / {r.hand_p90_mm:.0f} | "
            f"{r.ik_median_mm:.1f} | {r.arm_contacts} | {'yes' if r.fell else 'no'} |"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
