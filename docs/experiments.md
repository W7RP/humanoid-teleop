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
| forward | 61 N (6.1 N·s) | 89 N (8.9 N·s) | +46 % |
| backward | 38 N (3.8 N·s) | 66 N (6.6 N·s) | +74 % |
| left | 122 N (12.2 N·s) | 122 N (12.2 N·s) | 0 |
| right | 122 N (12.2 N·s) | 122 N (12.2 N·s) | 0 |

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
- **Left and right: identical for both controllers.** Each foot is only 6 cm
  wide, so ankle roll can shift the CoP about 2 cm out of the polygon's
  ±15 cm. The lateral limit is set by stance geometry, and balancing laterally
  would need load transfer between the legs (see
  [control.md](control.md#limitations)).
- **`posture`'s backward weakness is its resting offset.** It stands with its
  COM 3.6 cm behind the polygon centre, so it has 3.6 cm less room backward.

**Fall prediction.** After a 250 N push, the balance assessment reports
FALLING (capture point outside the support polygon) 40–60 ms after the push
begins. The fall flag trips 0.6 s after that.

These thresholds back the scenario tests in
`tests/integration/test_balance_scenarios.py`. The tests push about 10 N inside
the measured limits on each side.
