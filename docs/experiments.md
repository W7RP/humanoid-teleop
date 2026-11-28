# Experiments

Each experiment is a module under `src/humanoid_teleop/experiments/` and runs
against the full stack: physics, motor model, controller. Results below come
from the default configuration and are deterministic: re-running gives the
same numbers.

## Push recovery (Milestone 2)

**Question:** how hard can the standing robot be pushed before it falls, and
how much does the balance controller add over joint stiffness alone?

**Method** (`python -m humanoid_teleop.experiments.push_recovery`):

1. Reset to the standing posture and settle for 1 s.
2. Push the torso horizontally with a constant force for 100 ms, relative to
   the robot's heading.
3. Watch for 4 s. The trial fails if the ground-truth fall flag trips (pelvis
   below 0.45 m or tilted more than 60°).
4. Bisect the force between 0 and 600 N to within 5 N.

**Results** (largest force survived; impulse = force × 0.1 s):

| Direction | `posture` (stiff PD) | `balance` (DCM + ankle CoP) | Gain |
|---|---|---|---|
| forward | 56 N (5.6 N·s) | 89 N (8.9 N·s) | +59 % |
| backward | 38 N (3.8 N·s) | 66 N (6.6 N·s) | +74 % |
| left | 112 N (11.2 N·s) | 122 N (12.2 N·s) | +9 % |
| right | 112 N (11.2 N·s) | 122 N (12.2 N·s) | +9 % |

Re-measured in Milestone 6. Until then the feet's own friction (0.6) silently
overrode the configured floor friction (1.0); see
[locomotion.md](locomotion.md#what-tuning-found). With the configured value,
`balance` is unchanged, while `posture` lost 5 N forward and 10 N sideways
(previously 61 N and 122 N). That cause wasn't investigated further.

**Comparison with theory.** For the inverted pendulum with ankle torque
only, an impulse J gives the COM a velocity J/m and moves the DCM by
J/(m·ω). It's recoverable only if the DCM stays inside the reachable CoP
region, about d = 7.5 cm from the polygon centre in the sagittal plane after
the 1 cm margin:

$$ J_\text{max} \approx m\,\omega\,d = 33.3 \times 3.7 \times 0.075 \approx 9.3\ \text{N·s} $$

- **Forward: 8.9 N·s, 96 % of that bound.** For this model, there is little
  left to gain from a better ankle controller in this direction.
- **Backward: 6.6 N·s, 71 %, although the polygon is symmetric about its
  centre.** Traces show the CoP saturating correctly at the heel while the
  DCM keeps creeping backward. Two likely causes:
  - The push is applied at the torso, above the COM, so it also injects
    angular momentum, which the point-mass model ignores.
  - The robot rests with its COM about 1 cm behind the centre.

  Stiffer hips and knees (400 instead of 200) changed nothing. Pure torque
  ankles (kp = 0) moved backward to 70 N but forward down to 84 N. A hip
  strategy is the principled fix and is left for later.
- **Left and right: nearly the same for both controllers.** Each foot is only
  6 cm wide, so ankle roll can shift the CoP about 2 cm out of the polygon's
  ±15 cm. The lateral limit is set mostly by stance geometry, and balancing
  laterally would need load transfer between the legs (see
  [control.md](control.md#limitations)).
- **`posture`'s backward weakness is its resting offset.** It stands with its
  COM 3.6 cm behind the polygon centre, so it has 3.6 cm less room backward.

**Fall prediction.** After a 250 N push, the balance assessment reports
FALLING (capture point outside the support polygon) 40–60 ms after the push
begins. The fall flag trips 0.6 s after that.

These thresholds back the scenario tests in
`tests/integration/test_balance_scenarios.py`. The tests push about 10 N inside
the measured limits on each side.

## Estimation accuracy (Milestone 8)

**Question:** how close is the state rebuilt from noisy sensors to the truth,
and do the controllers still work on it?

**Method** (`python -m humanoid_teleop.experiments.estimation_accuracy`):
eight cases (standing, a push, walking in four directions, turning, walking
while turning) of 22 s, each starting with 2 s of standing. The controllers
run on the estimate, at sensor noise 0×, 1× and 3×; the same cases on
ground truth are the reference. Errors are sampled every 50 ms.

**Results** (details in [estimation.md](estimation.md#accuracy)): at 1×,
tilt stays within 0.1–0.2° RMS, heading within 2.2°, and drift within 9 cm
after 2–3 m of walking. The COM velocity, which feeds the capture point, is
within 1–4 cm/s. Seven of the eight cases survive; walking while turning
falls at 9 s. Perfect sensors change little. At 3× noise, contact flags
flicker and every walking case falls.

## Walking envelope (Milestone 6)

**Question:** which walking commands does the robot execute without falling,
and how closely does it track them?

Measured on ground truth (`--state-source ground_truth`); on the estimate, 18
of the 19 cases survive.

**Method** (`python -m humanoid_teleop.experiments.walking_envelope`): 19
cases of 60 s each, run in parallel. Fourteen are fixed commands (as the
keyboard gives them). Five are synthetic operators, whose gait drives the
legs and whose arms are teleoperated: walking, running, turning and strafing
in place, and the 58 s intent scenario. A case fails if the fall flag trips.
Velocities are averaged in the robot's heading frame after the first 4 s.

**Results:** all 19 survive. Turning tracks to 0.01 rad/s, and forward
walking is 10–20 % short. Backward walking overshoots by a third, and
sidestepping by 30 %. The table is in
[locomotion.md](locomotion.md#envelope), with the limits that
`--no-envelope` found.

**How the defaults were chosen.** Walking near its limits is chaotic: one
parameter change could flip a case from falling at 8 s to surviving 60 s and
back. The gains were therefore compared on a fixed battery of 26 hard cases
(turns with arm swing, arm motions, starts at different phases), not on any
single run. The battery was run ad hoc and is not scripted in this
repository. DCM gain 2 with foot-placement gain 0.7 survived 24 of the 26,
against 19 for the previous 3 and 0.5. The two failures are large
asymmetric arm poses while walking.

## Intent accuracy (Milestone 5)

`python -m humanoid_teleop.experiments.intent_accuracy`: a 58 s scripted
operator performs every intent, with labelled segments, through the full
perception path, at four landmark-noise levels. "Settled" excludes 1.5 s
after each label change.

| noise | exact intent set (settled) | missed segments | spurious activations | walk command ripple |
|---|---|---|---|---|
| 0 mm | 100 % | 0 | 2 | 0.008 m/s |
| 10 mm | 100 % | 0 | 2 | 0.008 m/s |
| 20 mm | 100 % | 0 | 2 | 0.010 m/s |
| 30 mm | 93.3 % | 1 (POINT) | 2 | 0.015 m/s |

Onset latency is 0.6–1.0 s from the segment start, of which 0.5 s is the
scripted operator moving into the pose. RUN takes 1.4 s; WALK and RUN release
after 1.0 s. At 30 mm a held hand appears to move at 0.25 m/s, so POINT never
holds. Per-intent tables and the tuning trail are in [intent.md](intent.md).

## Teleoperation tracking (Milestone 4)

`python -m humanoid_teleop.experiments.teleop_tracking`: a synthetic operator
drives the robot's upper body for 6 s per motion. The hand error is the
robot's measured hand against the retargeted goal, so it includes IK,
controller lag and contact.

| motion | hand error median / p90 (mm) | IK residual median (mm) | arm self-contacts | fell |
|---|---|---|---|---|
| arms | 5 / 11 | 0.5 | 0 | no |
| wave | 6 / 23 | 1.6 | 0 | no |
| look | 5 / 10 | 2.5 | 0 | no |
| lean | 3 / 14 | 1.1 | 0 | no |
| squat | 7 / 15 | 2.2 | 0 | no |
| walk | 125 / 177 | 1.2 | 0 | no |

Since Milestone 6, walking in place walks the robot. Its arms then follow
through a 0.5 s low-pass that leaves out most of the arm swing on purpose
([locomotion.md](locomotion.md)), which is the walk row's error. Standing,
it was 32 / 46 mm.

The path to these numbers is in [retargeting.md](retargeting.md). The first
end-to-end run had medians up to 190 mm, hands hitting the hips, and IK
branch flips of up to 188° between frames.

## Filter trade-off (Milestone 3)

**Question:** how much landmark jitter does each temporal filter remove, and
how much lag does it add, on arm and leg motion?

**Method** (`python -m humanoid_teleop.experiments.filter_tradeoff`): the
synthetic figure performs `wave` (an arm waving overhead) and `walk` (walking
in place: knee lifts and arm swing) for 8 s at 30 fps. Gaussian noise is added
to the metric landmarks, plus the matching amount in image space. The noisy
stream goes through each filter, and three measurements are taken on the
elbows, wrists, knees and ankles against ground truth:

- **error:** RMS distance (mm);
- **jitter:** RMS frame-to-frame change of the error / √2 (mm), the part a
  robot would turn into tremor;
- **lag:** the delay that best aligns the filtered track with the truth, in
  whole frames refined by a parabola.

Results with 10 mm noise, about what a poor webcam might give (error / jitter /
lag):

| Filter | wave | walk |
|---|---|---|
| none | 17.2 / 17.2 / 0 | 17.2 / 17.2 / 0 |
| exponential τ = 20 ms | 14.3 / 12.8 / 0 | 15.5 / 12.9 / 0 |
| exponential τ = 50 ms | 12.6 / 7.0 / 31 | 28.3 / 8.7 / 32 |
| exponential τ = 100 ms | 18.0 / 4.9 / 67 | 55.4 / 10.6 / 70 |
| One Euro f_min 1, β 0.5 | 21.7 / 4.6 / 89 | 61.0 / 11.7 / 79 |
| One Euro f_min 1, β 5 | 13.1 / 4.3 / 43 | 27.5 / 8.4 / 30 |
| **One Euro f_min 1, β 20 (default)** | **10.8 / 5.8 / 20** | **16.5 / 9.1 / 0** |
| One Euro f_min 1, β 50 | 11.9 / 7.9 / 0 | 14.5 / 10.6 / 0 |
| One Euro f_min 3, β 20 | 11.3 / 7.4 / 0 | 15.4 / 9.6 / 0 |

Across the three noise levels:

- **The textbook One Euro setting is wrong for limbs.** β = 0.5 lags
  80–90 ms. At 1 and 10 mm noise its total error is worse than no filter,
  because lag on a fast-moving wrist outweighs the noise it removes.
- **Exponential smoothing can't serve both motions.** A time constant that
  steadies the wave (100 ms) triples the error on the faster knee lifts.
- **β ≈ 20 is the balanced choice.**
  - 10 mm: jitter falls 3× (wave) and 1.9× (walk) for at most 20 ms of lag.
  - 30 mm: jitter roughly halves with no lag.
  - 1 mm (MediaPipe's own level on clean footage): it adds 4–11 mm of error,
    so `none` is better on clean, well-lit footage.

These are synthetic numbers with white noise. Real estimator errors are partly
correlated over time and sometimes jump (a limb flips to a wrong position),
which a frame-wise low-pass handles worse. Live-webcam measurements are still
to come.
