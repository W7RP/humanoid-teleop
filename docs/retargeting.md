# Retargeting and upper-body teleoperation

Milestone 4 connects the operator to the robot's upper body. The arms follow
the operator's arms, the waist follows their head and torso, and the
standing-balance controller keeps the robot on its feet throughout. The legs
are never driven by the operator.

```text
HumanSkeleton ──► Retargeter ──► arm goals (torso frame) ──► keep-out push ──► IK (per arm)
                     │                                                         │
                     └─► waist yaw / roll / pitch ──────────────────────────┐   │
                                                                            ▼   ▼
                                        UpperBodyCommand (joint targets, NaN = keep posture)
                                                          │
                      controller: rate limit ─► PD + reference velocity + gravity feedforward
                                  balance controller keeps the legs and ankles
```

| Module | Role |
|---|---|
| `kinematics/robot_model.py` | Forward kinematics, Jacobians, gravity torques and collision bounds from the robot description. Uses its own `MjData`, never the simulation's |
| `retargeting/mappings.py` | Robot arm geometry (shoulder, segment lengths), keep-out boxes |
| `retargeting/retargeter.py` | Skeleton to arm and waist goals |
| `retargeting/ik.py` | Damped-least-squares IK with null-space posture, active set and restarts |
| `retargeting/upper_body.py` | `UpperBodyTeleop`: goals to IK to joint targets, plus tracking measurement |
| `control/targets.py` | `UpperBodyCommand`, `TargetShaper` (rate limit), `GravityCompensation` |
| `app/teleop_input.py` | Where the session gets poses: a live thread, or stepped in simulated time |

## Retargeting

The operator's arm is about 0.56 m long; the G1's is 0.43 m (upper arm
0.185 m, forearm to palm 0.244 m). Positions therefore aren't copied. Each
human segment contributes its direction, which is replayed from the robot's
own shoulder with the robot's own segment lengths:

```text
elbow_goal = S_robot + L_upper · d_upper_arm
hand_goal  = elbow_goal + L_forearm · d_forearm
```

Both skeletons use the same body-frame convention (x forward, y left, z up,
attached to the torso), so directions transfer without a change of axes. The
operator's left arm drives the robot's left arm: this is teleoperation, not a
mirror.

**Waist.** The G1 has no neck, so "look left" becomes waist yaw (80 % of head
yaw, limited to ±60°), which turns the torso and with it the robot's head.
Torso lean becomes waist roll and pitch (limited to ±15°). In upper-body
mode, where torso pitch isn't observable, waist pitch keeps the posture.
Because looking around turns the robot's torso but not the operator's, the
arm goals are rotated back by the waist yaw; otherwise the arms would swing
every time the operator turned their head.

**Rest pose.** A relaxed human arm hangs straight down. The G1's wide hips
mean its own hanging arm points about 15° outward. Without correction, an
idle operator arm mapped the robot's upper arm into its torso. Arm directions
are turned outward by `neutral_abduction` × w, where
w = max(0, 1 − elevation/90°): fully at rest, not at all at shoulder height,
continuous in between.

**Keep-out.** Hand and elbow goals are pushed out of boxes around the pelvis
and hip links, derived from their collision geometry plus 6 cm. Each box has
a single exit direction, outward to the arm's own side. Choosing the nearest
face instead made goals flip between faces as a swinging hand passed the
hip, and the IK flipped arm branches with them (jumps of up to 188°
between frames). The torso is not a keep-out body: its bounding box includes
the shoulder housings, so a perfectly normal elbow beside the ribs counted as
inside it.

## Inverse kinematics

Per arm (7 joints), with weighted position tasks for the hand (weight 1) and
elbow (0.3), stacked as J = [√w_i J_i], e = [√w_i (target_i − p_i(q))]:

```text
J#  = Jᵀ (J Jᵀ + λ² I)⁻¹                     damped step (λ = 0.05 m)
dq  = J# e + (I − pinv(J) J) · μ (q_rest − q)  posture pull in the null space (μ = 0.1)
```

The step is scaled as a whole if any joint would move more than 0.3 rad, then
clamped to the joint limits minus 0.02 rad. A joint at a limit and pushed
further into it is removed from the step (active set). The solve stops at
3 mm, or when the hand error stops improving. Each frame warm-starts from the
previous solution. Seed postures (arm up, out and forward, found once at
start-up) are tried only if the warm start misses by more than 2 cm, and a
seed result is used only if it actually solves the task.

Each of those details fixed something observed:

| Symptom | Cause | Fix |
|---|---|---|
| Reachable targets stopped 8–15 mm short | posture regularization competing with the task | move the posture pull into the null space |
| An unreachable target ended 0.2 m worse than the geometric best | per-joint clipping of a huge near-singular step changed its direction, so the solver oscillated | scale the step as a whole |
| Still worse than the best | damped J#J is not a projector near singularities, so the posture leaked into the task | exact `pinv` for the projector |
| Arm stuck at a limit | clamping silently discarded the blocked component | active set |
| Arm jumping between branches every frame | hand and elbow can't both be met exactly (the G1's shoulder isn't a ball joint), so "not converged" triggered restarts | stall detection; restart only on large misses, and only accept solving restarts |

A typical update takes 0.3 ms per frame for both arms (worst case about
17 ms when a restart is needed).

## Control integration

The command is a joint-target vector with NaN for joints the operator
doesn't drive. Each control step (500 Hz), the controller:

1. **Rate-limits** the reference toward the command at no more than 4 rad/s.
   Commands arrive at camera rate (30 Hz); without this, every frame would be
   a step. Switching teleop off, or losing the operator for more than 0.5 s,
   eases the arms back to the posture through the same limiter.
2. **Uses the reference's own velocity** as the PD's velocity reference, so
   a moving target is followed rather than damped toward standstill. This
   alone took arm tracking from 19 mm to 6 mm, and the walk's arm swing from
   51 mm to 33 mm.
3. **Adds gravity feedforward** for the waist and arms, from the kinematic
   model at the measured posture and base orientation. A held arm sagged 8.4°
   without it, and 0.1° with it.

The legs, ankles and balance controller are unaffected. The robot stays
STABLE through every motion in the test set.

## Results

`python -m humanoid_teleop.experiments.teleop_tracking`: synthetic operator,
6 s per motion after 1 s of settling, sampled every 40 ms. Hand error is the
robot's measured hand against the goal, so it includes IK residual,
controller lag and anything physical.

| motion | hand error median / p90 (mm) | IK residual median (mm) | arm self-contacts | fell |
|---|---|---|---|---|
| arms (raise forward and sideways) | 5 / 11 | 0.5 | 0 | no |
| wave (overhead, elbow oscillating) | 6 / 23 | 1.6 | 0 | no |
| look (head ±45°, waist follows) | 5 / 10 | 2.5 | 0 | no |
| lean (torso ±15°) | 3 / 14 | 1.1 | 0 | no |
| squat (arms forward) | 6 / 12 | 2.0 | 0 | no |
| walk (arm swing at 0.9 Hz) | 32 / 46 | 1.2 | 0 | no |

The walk's error is mostly latency. Goals arrive at 30 Hz while the hand
moves at about 1 m/s, so even half a frame of delay is roughly 15–20 mm.

On real footage, the signer clip raises the robot's right arm with the elbow
bent, as the signer's is, and the robot stays STABLE.

## Running

```bash
python -m humanoid_teleop sandbox --teleop synthetic:wave        # or demo, arms, look, ...
python -m humanoid_teleop sandbox --teleop path/to/video.mp4
python -m humanoid_teleop sandbox --teleop webcam:0              # once a camera is attached
python -m humanoid_teleop headless --duration 10 --teleop synthetic:arms
```

In the sandbox, the operator view sits under the robot view, and the status
panel adds the teleop state (DRIVING / NO POSE / OFF), the hand error and the
IK residual per arm. The **Teleop** checkbox switches teleoperation on and
off; the arms ease back to posture when it's off.

`sandbox` runs perception on its own thread and uses whatever pose is newest,
as a real robot would. `headless` steps the source in simulated time, so a
recorded or synthetic run gives the same robot motion every time
(`tests/integration/test_teleop.py` checks this bit for bit).

## Limitations

- **No hand orientation or grasping.** MediaPipe's hand landmarks are too
  coarse for wrist orientation, so the wrists stay near neutral (posture
  pull). Hands need the dexterous G1 model and a hand tracker.
- **No head pitch.** The G1 has no neck, and waist pitch is reserved for torso
  lean.
- **Hands can still touch the chest.** The torso isn't a keep-out body;
  reaching across the body can bring a hand into contact with it.
- **Depth.** Forward/backward arm motion relies on MediaPipe's weakest axis.
- **Latency.** At 30 Hz the robot is always at least one camera frame behind;
  fast motion shows it.
- **Not yet run with a live operator.** The webcam path is the same code as
  video files, but hasn't been exercised.
