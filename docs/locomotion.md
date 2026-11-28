# Locomotion

Milestone 5 turned walking in place into a `LocomotionCommand`. Milestone 6
makes the robot walk it. The operator steps in place, turns their shoulders or
steps aside, and the robot walks forward, turns or sidesteps under full
physics. A keyboard drive does the same without an operator.

![Walking in place drives the robot: grey footprints are the committed footholds, yellow the swing foot's target](images/walking_operator.png)

```text
LocomotionCommand (operator intent, or keyboard)
   │
   ▼
envelope clamp ─► step velocity ramp ─► footstep planner ─► DCM plan (CoP, capture point)
                                              │                    │
                                              ▼                    ▼
                             swing trajectory, stance feet    CoP feedback ─► contact wrenches
                                              │                                     │
                                              ▼                                     ▼
                                   leg IK (pelvis ↔ foot)             g(q) − Jᵀλ feedforward
                                              │                                     │
                                              └──────────► joint PD + feedforward ◄─┘
```

| Module | Role |
|---|---|
| `locomotion/footstep_planner.py` | Envelope clamp, per-step velocity ramp, footholds along a unicycle path |
| `locomotion/trajectory_generator.py` | DCM (capture point) plan by backward recursion, swing-foot path |
| `locomotion/leg_kinematics.py` | Six-joint leg IK: a flat foot at a position and heading, relative to the pelvis |
| `locomotion/gait_controller.py` | `WalkingController`: phases, touchdown, foot placement, leg targets, wrenches |
| `locomotion/wrench.py` | Splits the desired ground force over the feet; contact-consistent torques |
| `experiments/walking_envelope.py` | Survival and velocity tracking per command |

`BalanceController` owns a `WalkingController`. While it walks, the legs
follow the walking targets and the waist and arms follow the operator as
before. While it stands, the standing balance of Milestone 2 runs unchanged.
Posture mode has no walking. Upper-body teleoperation never depends on
walking working.

## Phases

| Phase | What happens | Ends |
|---|---|---|
| STANDING | standing balance, no walking output | a command above 0.02 |
| LOWERING | the pelvis sinks 0.777 → 0.72 m over 1 s (bent knees keep the legs away from the straight-knee singularity) | after 1 s |
| STEPPING | double support 0.2 s, then single support 0.4 s, alternating feet | velocity ramped to zero and the feet together |
| SETTLING | both feet down, CoP to the middle | 0.7 s, or a new command (steps resume) |
| RAISING | the pelvis back to standing height | after 1 s; standing balance takes over |

A step is 0.6 s, so the cadence is 1.67 steps/s at every speed. Faster
walking takes longer steps rather than quicker ones.

## How a step is made

**Command.** The command is clamped to the envelope (below), then ramped
toward per step: by at most 0.1 m/s forward and sideways and 0.15 rad/s of
yaw per step. A detection edge or a key press never becomes a step change of
stride. Stopping is the same ramp down to zero, followed by a closing step
that brings the feet together.

**Footholds.** A unicycle path. The path centre is anchored at the stance
foot. Each step advances the heading by ω·T and the centre by the
heading-frame velocity times T, and places the foot half a step width
(0.238 m) to its side. Three steps are planned ahead, and the last one closes
the stance.

**Centre of pressure and capture point.** The CoP reference sits on the
stance foot in single support, 2 cm ahead of the ankle, and ramps linearly
between feet in double support. The DCM reference ξ comes from integrating
ξ̇ = ω(ξ − p) backward from rest at the end of the plan. It always
anticipates the next foothold, with ω = √(g/z) for z = 0.68 m. Each control
step, the CoP command is

$$ p_\text{cmd} = p_\text{ref} + \left(1 + \frac{k}{\omega}\right)(\xi - \xi_\text{ref}), \qquad k = 2\ \text{s}^{-1} $$

and the COM reference follows ξ_ref. The pelvis is placed where the COM
should be, minus the measured COM–pelvis offset (low-passed at 50 ms), so arm
poses that move the COM are absorbed.

**Foot placement.** The CoP can barely move. The G1's collision feet are
5–6 cm wide, which leaves ±1.5 cm of lateral CoP authority once a margin is
kept. Most balancing is therefore done by stepping. During swing the
foothold moves by 0.7 × the capture-point error predicted at touchdown, up to
15 cm. It never comes closer than 16 cm sideways to the stance foot, and it
freezes for the last 15 % of the swing.

**Touchdown is an event.** A swing ends when the foot touches after 60 % of
its time, or 0.1 s late at most, while it keeps reaching 1 cm below the
floor. The foothold is then the measured position, and the next steps are
replanned from there.

**Legs.** The swing leg is solved against the pelvis as it actually is, so
the foot lands where planned, whatever the torso is doing. The stance legs
are solved against the planned pelvis, which is what moves the body.
Each stance foot is taken at its measured yaw (see the tuning trail).
Stance hips get torso pitch feedback (0.5 rad/rad). Stance ankles are nearly
limp (kp 10). Their torque comes from the wrench instead.

**Torques.** The desired ground force m·(ω²(c − p_cmd), g) goes to the
stance feet. In single support it all goes at the CoP. In double support it
is split by where the CoP falls between the feet, and the residual moves each
foot's CoP. No yaw moment is commanded (M_z = 0). The feedforward for every
joint is

$$ \tau_\text{ff} = \big[g(q) - \textstyle\sum_i J_i^\top \lambda_i\big]_\text{joints} $$

which is gravity compensation that knows the feet carry the robot. The
statics test checks the floating-base rows: when the weight is carried under
the COM, they vanish to 1e-6. PD on the leg targets corrects the rest.

**Upper body while walking.** Waist and arm targets pass a 0.5 s low-pass
and a 2 rad/s speed cap. The waist is held stiffer (kp 400) and the arms
twice as stiff as when standing. Pointing or reaching still comes through,
but an operator's walking arm swing (about 25° at 0.9 Hz) mostly does not.

## Driving

| Source | How | Priority |
|---|---|---|
| Keyboard | W/S forward/back, A/D sideways, Q/E turn; click the robot view first | overrides the operator while a key is held |
| Operator | WALK/RUN, TURN, STRAFE intents (Milestone 5) | whenever teleop is on and a pose is current |
| Code / tests | `SimulationSession.drive(command)`; `drive(None)` releases | as keyboard |

Cadence maps to speed in the robot's range: 1 step/s is 0.05 m/s, 2 is 0.1,
2.6 (RUN) is 0.2, and 3.5 is 0.3. A synthetic operator running in place
(3 steps/s) walks the robot at 0.24 m/s. The status panel shows the phase,
who is driving, the executed command (orange when clamped) and the step
count. The 3D view draws the committed footholds and the swing target.

## Envelope

`python -m humanoid_teleop.experiments.walking_envelope` runs 19 cases for
60 s each, in parallel. Velocities are averaged in the heading frame after
the first 4 s.

| Command (fwd m/s, left m/s, yaw rad/s) | Achieved | 60 s |
|---|---|---|
| +0.05, 0, 0 | +0.02, 0, 0 | yes |
| +0.10, 0, 0 | +0.08, 0, 0 | yes |
| +0.15, 0, 0 | +0.13, 0, 0 | yes |
| +0.25, 0, 0 | +0.23, 0, 0 | yes |
| −0.15, 0, 0 | −0.20, 0, 0 | yes |
| 0, ±0.10, 0 | −0.03, ±0.13, 0 | yes |
| +0.10, +0.05, 0 | +0.08, +0.06, 0 | yes |
| 0, 0, +0.15 / ±0.30 | 0, 0, +0.15 / ±0.31 | yes |
| +0.10, 0, +0.20 / −0.30 | +0.08, 0, +0.21 / −0.31 | yes |
| +0.5, +0.3, +1.0 (clamped to 0.1, 0, 0.3) | +0.08, +0.03, +0.31 | yes |
| operator walking / running in place | +0.06 / +0.23 | yes |
| operator turning, strafing, full 58 s scenario | | yes |

Every case survives. Turning tracks to within 0.01 rad/s. Forward walking
is 10–20 % short of the command, and slow steps fall short the most.
Backward walking overshoots by a third, and sidestepping by 30 % with a
0.03 m/s backward drift. The steps land where planned; the difference is
in how far the body travels over each step.

The configured limits come from `--no-envelope`, which runs commands as
given:

| Limit | Value | Basis |
|---|---|---|
| forward | 0.25 m/s | 0.3 held 60 s, also under walking, running and raised operator arms |
| backward | 0.15 m/s | 0.2 holds 60 s too; kept for margin |
| sideways | 0.1 m/s | 0.15 fell after 5 s |
| yaw rate | 0.3 rad/s | 0.5 holds with still arms but fell with swinging ones |
| while turning | forward 0–0.1 m/s, no sideways | (0.15, 0.3) held with still arms, fell in 7–8 s with swinging ones; sideways or backward while turning fell in 4–5 s |

## What tuning found

Each row is something that broke, in order of discovery. The first half
made a prototype walk; the second made it survive an operator.

| Symptom | Cause | Fix |
|---|---|---|
| The stance hip sagged sideways in every single support | gravity compensation computed as if the pelvis were bolted down | g(q) − Jᵀλ with the feet carrying the weight |
| Steps landed short and the robot drifted backward | the PD chased each moving target from behind | target velocities as feedforward |
| Steps stumbled whenever a foot met the floor early or late | touchdown by the clock | touchdown by contact, inside a window |
| The swing foot landed off target when the torso leaned | swing IK against the planned pelvis | swing IK against the measured pelvis |
| The double-support CoP command did nothing | one ankle PD per foot can't place a shared CoP | an explicit wrench split over both feet |
| The stance foot spun in place | the wrench commanded a yaw moment the foot can't hold | M_z = 0, and a soft hip yaw (kp 150) |
| The robot fell turning through ±180° | a heading difference without wrapping | wrap-safe yaw everywhere |
| Stepping arms tipped the robot: 0.25 rad of waist shake, an arm into the torso | standing gains on the waist and arms | stiffer waist and arms while walking |
| An operator running in place spun the feet on the floor | `floor_friction: 1.0` never applied: the G1's foot geoms have priority 1 and friction 0.6, and MuJoCo takes the higher priority's values | the floor outranks the robot, so the configured friction governs |
| … and still spun them | the arm pump: about 6 rad/s at 3 steps/s | a 2 rad/s cap on the upper body while walking |
| Every turn command fell within 7–36 s, except a lucky 0.3 rad/s | a stance foot that slipped 10–20° in yaw was still assumed to be where it landed, so the pelvis lagged by the slip. The swing hip twisted to make up for it and slipped the stance foot further | stance feet at their measured yaw (measured position as well made it worse) |
| Turning with an operator's arm swing fell after 5–12 s | the operator's arms swing at 0.9 Hz and the robot strides at 0.83 Hz. They drift through every phase relation, and some push the turn over | a 0.5 s low-pass on the upper body while walking |
| Failures came and went with every parameter change | walking near the edge is chaotic: one case is luck | a fixed 26-case battery of turns, arm motions and start offsets (run ad hoc, not scripted in this repository). DCM gain 3 → 2 and placement gain 0.5 → 0.7 took it from 19 to 24 of 26 |

Tried and dropped: a flat-foot ankle correction (worse), torsional friction and
elliptic friction cones (worse), MuJoCo's no-slip solver (no change), a stiffer
swing hip yaw (fixed turning in place but not walking while turning), and
fading out the jump in leg targets at lift-off (much worse: the jump is the
swing leg catching up with where the pelvis really is).

## Limitations

- **Big asymmetric arm poses while walking can tip it.** An arm raised
  overhead while turning, or one arm out sideways while walking diagonally,
  fell within 7 s. The narrow feet leave little lateral margin.
- **Slow, flat-footed and fixed cadence.** It walks at most 0.25 m/s
  (configured), always at 1.67 steps/s, with flat feet and no toe-off.
  "Running" is faster walking; nothing leaves the ground.
- **Turning is the weak axis.** It is limited to slow forward walking at
  0.3 rad/s, with no sidestep or backward step while turning.
- **The arms lag while walking.** The low-pass that stabilizes turning makes
  a walking robot's hands trail the operator's by 10–15 cm when the arms
  swing.
- **Flat ground only.** No terrain, stairs or obstacle avoidance. The
  footstep planner places feet; it does not choose where.
- **Measured on ground truth.** The tables above come from Milestone 6, when
  controllers read the simulator's state (`--state-source ground_truth`
  reproduces them). On the sensor-based estimate (Milestone 8), 18 of the 19
  envelope cases survive 60 s, and walking while turning is the weak axis; see
  [estimation.md](estimation.md).
- **Speed.** Headless, walking ran at 2.4× real time on ground truth (1.8×
  with the estimator since Milestone 8), with leg IK at about 40 % of the
  controller's time. The sandbox walks at 0.7–0.9× real time on
  WSLg, where rendering costs most.
