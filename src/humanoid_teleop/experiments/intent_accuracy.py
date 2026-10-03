"""Intent recognition accuracy against the labelled synthetic scenario.

The scripted operator (``perception/scenario.py``) performs every intent in
turn, each segment labelled with the intents a correct recognizer reports.
Gaussian landmark noise is added at several levels; the full perception path
(filter, skeleton, intent) runs on it. Per intent:

* recall: fraction of labelled frames where the intent is reported
* settled recall: the same, leaving out the first ``SETTLE`` seconds after
  every label change, which separates steady-state correctness from latency
  (the scripted operator alone takes 0.5 s to move into each pose)
* false-positive rate: fraction of unlabelled frames where it is reported
* onset latency: segment start to first report inside the segment (mean)
* release latency: segment end to the report clearing (mean)
* spurious: reports that start outside any labelled segment

plus the fraction of frames whose whole intent set is exactly right, and the
ripple (std) of the forward-velocity command over the steady part of walking.

Run: ``python -m humanoid_teleop.experiments.intent_accuracy``
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from humanoid_teleop.app.perception_pipeline import PerceptionPipeline
from humanoid_teleop.common.config import AppConfig, load_config
from humanoid_teleop.motion.intent import Intent
from humanoid_teleop.perception.scenario import DURATION, SEGMENTS, scenario_pose
from humanoid_teleop.perception.synthetic import SyntheticPoseSource

EVALUATED = tuple(i for i in Intent if i is not Intent.IDLE)
STEADY_WALK = (26.5, 30.0)  # s inside the first walk segment, after onset
SETTLE = 1.5  # s after a label change excluded from the settled scores


@dataclass(frozen=True)
class IntentScore:
    intent: Intent
    recall: float
    settled_recall: float
    false_positive_rate: float
    settled_false_positive_rate: float
    onset_latency: float  # s, mean over labelled segments (NaN if never detected)
    release_latency: float  # s
    missed_segments: int
    spurious: int


@dataclass(frozen=True)
class AccuracyReport:
    noise_mm: float
    exact_match: float
    settled_exact_match: float
    walk_velocity_ripple: float  # m/s
    scores: tuple[IntentScore, ...]


def _segments() -> list[tuple[float, float, frozenset[str]]]:
    out, start = [], 0.0
    for segment in SEGMENTS:
        out.append((start, start + segment.duration, segment.labels))
        start += segment.duration
    return out


def evaluate(config: AppConfig, noise_mm: float) -> AccuracyReport:
    synthetic = dataclasses.replace(
        config.synthetic,
        world_noise=noise_mm / 1000.0,
        image_noise=noise_mm
        / 1000.0
        * config.synthetic.focal_length
        / config.synthetic.camera_distance,
    )
    noisy = dataclasses.replace(config, synthetic=synthetic)
    source = SyntheticPoseSource("scenario", synthetic, DURATION, scenario_pose)
    pipeline = PerceptionPipeline(source, noisy, noisy.filter.kind)
    times, detected, forward = [], [], []
    while (result := pipeline.step()) is not None:
        times.append(result.raw.timestamp)
        detected.append(result.intent.active)
        forward.append(result.intent.command.forward_velocity)
    pipeline.close()
    t = np.array(times)
    segments = _segments()
    truth = [
        next(lab for start, end, lab in segments if start <= x < end or x >= DURATION) for x in t
    ]
    changes = [
        start
        for (start, _, labels), (_, _, before) in zip(segments[1:], segments, strict=False)
        if labels != before
    ]
    settled = np.array([not any(0.0 <= x - c < SETTLE for c in changes) for x in t])

    scores = []
    for intent in EVALUATED:
        on = np.array([intent in d for d in detected])
        labelled = np.array([intent.value in lab for lab in truth])
        onsets, releases, missed = [], [], 0
        for start, end, labels in segments:
            if intent.value not in labels:
                continue
            inside = np.flatnonzero((t >= start) & (t < end) & on)
            if len(inside) == 0:
                missed += 1
                continue
            onsets.append(t[inside[0]] - start)
            after = np.flatnonzero((t >= end) & ~on)
            if len(after):
                releases.append(t[after[0]] - end)
        rises = np.flatnonzero(on[1:] & ~on[:-1]) + 1
        spurious = int(sum(not labelled[i] for i in rises))
        scores.append(
            IntentScore(
                intent=intent,
                recall=float(on[labelled].mean()) if labelled.any() else math.nan,
                settled_recall=float(on[labelled & settled].mean()),
                false_positive_rate=float(on[~labelled].mean()),
                settled_false_positive_rate=float(on[~labelled & settled].mean()),
                onset_latency=float(np.mean(onsets)) if onsets else math.nan,
                release_latency=float(np.mean(releases)) if releases else math.nan,
                missed_segments=missed,
                spurious=spurious,
            )
        )
    correct = np.array(
        [{i.value for i in d} == set(lab) for d, lab in zip(detected, truth, strict=True)]
    )
    steady = (t >= STEADY_WALK[0]) & (t < STEADY_WALK[1])
    ripple = float(np.std(np.array(forward)[steady]))
    return AccuracyReport(
        noise_mm, float(correct.mean()), float(correct[settled].mean()), ripple, tuple(scores)
    )


def _fmt(value: float, scale: float = 1.0, digits: int = 2) -> str:
    return "—" if math.isnan(value) else f"{value * scale:.{digits}f}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path)
    parser.add_argument("--noise-mm", default="0,10,20,30")
    args = parser.parse_args(argv)
    logging.disable(logging.WARNING)
    config = load_config(args.config)
    for noise in (float(v) for v in args.noise_mm.split(",")):
        report = evaluate(config, noise)
        print(
            f"\n### noise {noise:g} mm: exact match {100 * report.exact_match:.1f} % "
            f"(settled {100 * report.settled_exact_match:.1f} %), "
            f"walk velocity ripple {report.walk_velocity_ripple:.3f} m/s\n"
        )
        print(
            "| intent | recall (settled) | false pos. (settled) | onset (s) | release (s) "
            "| missed | spurious |"
        )
        print("|---|---|---|---|---|---|---|")
        for s in report.scores:
            print(
                f"| {s.intent.value} | {_fmt(s.recall, 100, 0)} % "
                f"({_fmt(s.settled_recall, 100, 0)} %) | "
                f"{_fmt(s.false_positive_rate, 100, 1)} % "
                f"({_fmt(s.settled_false_positive_rate, 100, 1)} %) | {_fmt(s.onset_latency)} | "
                f"{_fmt(s.release_latency)} | {s.missed_segments} | {s.spurious} |"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
