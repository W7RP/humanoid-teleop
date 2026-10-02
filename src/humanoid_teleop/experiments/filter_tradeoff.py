"""Filter trade-off: how much jitter each temporal filter removes, and what lag it costs.

Synthetic motions provide exact ground truth. Gaussian noise of a given
standard deviation is added to the metric landmarks (and proportionally to
the image landmarks), the noisy stream goes through each filter, and three
numbers are measured on the moving limb landmarks (elbows, wrists, knees,
ankles):

* error  RMS distance between filtered and true positions (mm)
* jitter RMS frame-to-frame change of that error, / sqrt(2) (mm): the
         high-frequency part of the error, what makes a robot arm tremble
* lag    the delay (ms) that best aligns filtered with true positions
         (whole frames, refined by a parabola through the best three)

Run: ``python -m humanoid_teleop.experiments.filter_tradeoff``
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from humanoid_teleop.common.config import AppConfig, FilterConfig, FilterKind, load_config
from humanoid_teleop.common.math import FloatArray
from humanoid_teleop.perception.pose_types import Landmark, PoseFrame
from humanoid_teleop.perception.synthetic import MOTIONS, render_pose
from humanoid_teleop.perception.temporal_filter import make_filter

LIMB_LANDMARKS = [
    Landmark.LEFT_ELBOW,
    Landmark.RIGHT_ELBOW,
    Landmark.LEFT_WRIST,
    Landmark.RIGHT_WRIST,
    Landmark.LEFT_KNEE,
    Landmark.RIGHT_KNEE,
    Landmark.LEFT_ANKLE,
    Landmark.RIGHT_ANKLE,
]
DURATION = 8.0  # s of each motion
MAX_LAG_FRAMES = 15


@dataclass(frozen=True)
class Candidate:
    label: str
    kind: FilterKind
    config: FilterConfig


@dataclass(frozen=True)
class Score:
    error_mm: float
    jitter_mm: float
    lag_ms: float


def candidates(base: FilterConfig) -> list[Candidate]:
    def euro(min_cutoff: float, beta: float) -> Candidate:
        cfg = dataclasses.replace(base, one_euro_min_cutoff=min_cutoff, one_euro_beta=beta)
        return Candidate(f"one_euro fc={min_cutoff:g} beta={beta:g}", "one_euro", cfg)

    def expo(tau: float) -> Candidate:
        cfg = dataclasses.replace(base, exponential_time_constant=tau)
        return Candidate(f"exponential tau={1000 * tau:g} ms", "exponential", cfg)

    return [
        Candidate("none", "none", base),
        expo(0.02),
        expo(0.05),
        expo(0.1),
        euro(1.0, 0.5),
        euro(1.0, 5.0),
        euro(2.0, 5.0),
        euro(1.0, 20.0),
        euro(0.5, 20.0),
        euro(1.0, 50.0),
        euro(3.0, 20.0),
    ]


def _truth_and_noisy(
    config: AppConfig, motion: str, noise: float, seed: int
) -> tuple[FloatArray, list[PoseFrame]]:
    synthetic = dataclasses.replace(
        config.synthetic,
        world_noise=noise,
        image_noise=noise * config.synthetic.focal_length / config.synthetic.camera_distance,
    )
    rng = np.random.default_rng(seed)
    times = np.arange(0.0, DURATION, 1.0 / synthetic.frame_rate)
    truth = np.array([render_pose(MOTIONS[motion](t), synthetic, t).world_points for t in times])
    noisy = [render_pose(MOTIONS[motion](t), synthetic, t, rng) for t in times]
    return truth, noisy


def score(config: AppConfig, candidate: Candidate, motion: str, noise: float) -> Score:
    truth, noisy = _truth_and_noisy(config, motion, noise, seed=config.synthetic.seed)
    pose_filter = make_filter(candidate.kind, candidate.config, confidence_threshold=0.5)
    filtered = np.array([pose_filter.update(pose).world_points for pose in noisy])
    error = (filtered - truth)[:, LIMB_LANDMARKS]
    rms = float(np.sqrt(np.mean(np.sum(error**2, axis=2))))
    jitter = float(np.sqrt(np.mean(np.sum(np.diff(error, axis=0) ** 2, axis=2)) / 2.0))

    def misalignment(lag: int) -> float:
        shifted = filtered[lag:, LIMB_LANDMARKS] - truth[: len(truth) - lag, LIMB_LANDMARKS]
        return float(np.mean(np.sum(shifted**2, axis=2)))

    costs = [misalignment(lag) for lag in range(MAX_LAG_FRAMES + 1)]
    best = int(np.argmin(costs))
    lag = float(best)
    if 0 < best < MAX_LAG_FRAMES:
        # Parabola through the minimum and its neighbours: sub-frame resolution.
        left, mid, right = costs[best - 1], costs[best], costs[best + 1]
        curvature = left - 2 * mid + right
        if curvature > 0:
            lag += 0.5 * (left - right) / curvature
    return Score(1000 * rms, 1000 * jitter, 1000 * lag / config.synthetic.frame_rate)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path)
    parser.add_argument("--motions", default="wave,walk")
    parser.add_argument("--noise-mm", default="1,10,30", help="noise std values (mm)")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    motions = args.motions.split(",")
    for noise_mm in (float(v) for v in args.noise_mm.split(",")):
        print(f"\n### noise {noise_mm:g} mm\n")
        header = " | ".join(f"{m} error / jitter / lag" for m in motions)
        print(f"| filter | {header} |")
        print("|---|" + "---|" * len(motions))
        for candidate in candidates(config.filter):
            cells = []
            for motion in motions:
                s = score(config, candidate, motion, noise_mm / 1000.0)
                cells.append(f"{s.error_mm:5.1f} / {s.jitter_mm:5.1f} / {s.lag_ms:3.0f}")
            print(f"| {candidate.label} | {' | '.join(cells)} |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
