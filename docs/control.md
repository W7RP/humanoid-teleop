# Control

Milestone 2 adds the lower half of the control stack: joint PD control, a
motor model on the physics side, and a standing balance controller. Upper-body
targets (Milestone 4) feed into the same joint-target interface. While the
robot walks (Milestone 6), the balance controller hands the legs to the
walking controller ([locomotion.md](locomotion.md)) and keeps the upper body.

```text
RobotState (ground truth for now; the estimator's output from Milestone 8)
     │
     ▼
assess_balance ──► BalanceAssessment (support polygon, COM, DCM, margin, status)
     │                     │
     │                     ▼
     │        StandingBalanceController ──► CoP command ──► ankle feedforward torques
     ▼                                                              │
standing posture ──► JointTargets (q_ref, qd_ref = 0, tau_ff) ◄─────┘
                          │
                          ▼
                 JointPDController ──► torque command
                          │
                          ▼                       (physics side)
                 MujocoSimulation ──► MotorModel: torque-speed envelope ──► mj_step
```

The controller runs at 500 Hz, once per physics step (`control.rate_hz`). The
loop (`app/control_loop.py`) supports slower rates by holding the torque
command between control steps, like a real joint bus.

## Controller modes

Three controllers share one interface (`control/controller.py`). The sandbox
can switch between them while running, and the experiments compare them.

| Mode | What it does |
|---|---|
| `passive` | Zero torque. The robot collapses (Milestone 1 behaviour). |
| `posture` | Stiff PD on every joint to the standing posture. No COM feedback. |
| `balance` | Softer PD, nearly limp ankles, and the centre-of-pressure controller below. |

All three report the same `BalanceAssessment`, so the UI and tests measure them
identically.

## Joint PD

$$ \tau = k_p\,(q_\text{ref} - q) + k_d\,(\dot q_\text{ref} - \dot q) + \tau_\text{ff} $$

Position targets are clamped into the joint range, so an unreachable target
can't drive a joint into its end stop. Torques are clamped to the actuator
limits. Gains come from name-matching rules in the config (first match wins),
for example `hip` → 200/5, `ankle` → 10/1.

The standing posture is the `stand` keyframe with bent knees: hip pitch
−0.2 rad, knee 0.4 rad, ankle pitch −0.2 rad. With hip = −a, knee = 2a and
ankle = −a, the feet stay flat and the torso upright, and the legs are away
from the straight-knee singularity, which walking will need. Reset places
this posture with the lowest foot contact point exactly on the floor.

### What it takes to stand on joint stiffness alone

Pure joint PD has no notion of where the COM is, so it stands only if the
joint stiffness beats gravity's "negative stiffness":

- **Ankles.** A stiff-ankle inverted pendulum needs a total ankle stiffness
  above m·g·h = 33.3 kg × 9.81 × 0.7 m ≈ 230 N·m/rad. Two ankles at
  100 N·m/rad fell backward. At 300 each, the ankles held.
- **Hips and knees.** At 200 N·m/rad the knees sagged 0.08 rad under load,
  the trunk rotated back, and the COM moved further back, which loaded the
  knees more until the robot toppled. At 400 the robot stands.

So `posture` uses 400/400/300 (hip/knee/ankle). Even then it rests with its
COM 3.6 cm behind the centre of the support polygon, because nothing tells
it where the centre is.

## Balance: the ankle strategy

### Model

Linear inverted pendulum: COM c at height z above the ground, centre of
pressure (CoP) p.

$$ \ddot c = \omega^2 (c - p), \qquad \omega = \sqrt{g / z} \approx 3.7\ \text{s}^{-1} $$

The divergent component of motion (DCM), also called the instantaneous
capture point, is

$$ \xi = c + \dot c / \omega, \qquad \dot\xi = \omega(\xi - p) $$

The DCM runs away from the CoP. Since the CoP can only lie inside the support
polygon, **a DCM outside the polygon cannot be brought back without
stepping**. That single fact defines both the controller and the
FALLING status.

### Control law

Choose p so that the DCM error decays exponentially at rate k:

$$ p_\text{cmd} = \xi + \frac{k}{\omega}(\xi - \xi_\text{ref}) \;\Rightarrow\; \dot\xi = -k\,(\xi - \xi_\text{ref}) $$

Here ξ_ref is the support polygon's centroid and k = 3 s⁻¹
(`control.balance.dcm_gain`). p_cmd is clamped into the polygon shrunk by
1 cm (`support_margin`). When the clamp is active, the command is reported as
SATURATED.

### Realizing the CoP with ankle torques

Each foot in contact moves its own CoP by the same offset from its
centroid, so the net CoP moves by that offset. For a foot with normal force F
and the desired CoP at offset d from the ankle (forward and lateral in the
foot frame), static equilibrium of the foot gives the ankle torques

$$ \tau_\text{pitch} = F\,d_\text{forward}, \qquad \tau_\text{roll} = -F\,d_\text{lateral} $$

These torques go in as PD feedforward. The ankles' own PD gains are low
(kp = 10) so they don't fight it. F comes from the simulated foot contact
forces, which stand in for the foot force sensors of Milestone 8. In the
simulator, the CoP measured from the contact forces tracks the command to
within about 1 cm, even during saturated recoveries.

### Status

| Status | Condition |
|---|---|
| STABLE | DCM within 2 cm of its reference and COM speed below 5 cm/s |
| RECOVERING | otherwise, with the DCM inside the support polygon |
| FALLING | DCM outside the polygon (stability margin < 0), or no foot on the ground |
| FALLEN | the ground-truth fall flag from the simulation (set by the session, not the controller) |

FALLING is a prediction and FALLEN is the outcome. After a 250 N push
(forward or backward), FALLING appears 40–60 ms after the push starts and
FALLEN 0.6 s later. After a 120 N push, which is just past the limit, the lead
is 1.05 s. A stepping controller would need exactly that lead time.

Recovery time runs from the first non-STABLE status to the next STABLE one.
It only counts after the robot has been STABLE once, so the settle after a
reset is not reported as a recovery.

## Motor model

The motor model is a hardware property, so it lives in the simulation
(`simulation/actuators.py`) and is re-evaluated every physics step, whatever
the controller asked for:

- Braking (torque opposing motion) always gets the full torque limit T.
- Driving gets T up to half the speed limit W, then a linear fall to 0 at W.

Speed limits are the G1's no-load values from Unitree's URDF: 20 rad/s for
the hip roll and knee, 32 for the hip pitch/yaw and waist yaw, 30 for the
ankles and waist roll/pitch, 37 for the arms, and 22 for wrist pitch/yaw.
Unitree publishes no torque-speed curve, so the knee at 0.5 W is an
assumption (`robot.torque_speed_knee_fraction`). A free forearm that reached
44 rad/s in Milestone 1 is now held to its 37 rad/s limit.

## Upper-body commands (Milestone 4)

`posture` and `balance` take an optional `UpperBodyCommand`: joint targets for
the waist and arms, with NaN where the posture should hold. Each control step
the reference is rate-limited toward the command (4 rad/s). The reference's
velocity becomes the PD's velocity reference, and gravity feedforward from the
kinematic model is added for the driven joints. Leg and ankle targets are
untouched, so the balance controller behaves exactly as before; the arm
motions are just another disturbance for it. Details are in
[retargeting.md](retargeting.md#control-integration).

## Crouching (Milestone 5)

The command's crouch depth (0..1) moves the stance between the standing
posture and `control.crouch_posture` (hip −0.7, knee 1.4, ankle −0.7 rad: the
same feet-flat pattern), at no more than `crouch_max_velocity` (1 rad/s) on
the leg joints. Static tests at bends a = 0.2, 0.5 and 0.7 rad stood STABLE
with 8–12 mm of COM error. At 0.9 rad the ankle pitch limit (−0.87 rad) left
the foot unable to stay flat, and the robot fell. The operator-driven crouch
lowers the pelvis from 0.777 to 0.613 m and stays STABLE throughout.

## Limitations

- **Sagittal only, in practice.** Each foot is 6 cm wide. Ankle roll can move
  the lateral CoP only about 2 cm, nowhere near the ±15 cm of the
  double-support polygon. Moving it further means shifting load between the
  legs (a hip load/unload strategy), which isn't implemented. Lateral push
  tolerance is nearly the same with and without the balance controller (see
  [experiments.md](experiments.md)), so it comes from stance geometry alone.
- **No hip strategy and no stepping while standing.** Once the CoP saturates,
  the robot can't generate more restoring moment. The walking controller does
  capture-point foot placement, but a push to a standing robot isn't
  answered with a step: that would need push detection to start walking.
- **No gravity compensation in the legs while standing.** The PD loops carry
  the legs' gravity load as steady-state error: about 1 cm of COM offset in
  `balance`, 3.6 cm in `posture`. (The arms have gravity compensation since
  Milestone 4, and walking uses contact-consistent gravity torques for every
  joint.)
- **State from the estimator.** Since Milestone 8, controllers are given
  the state estimated from simulated sensors by default; ground truth is one
  switch away (`estimation.state_source`). See [estimation.md](estimation.md).
- **Python speed.** With the control layer in pure Python, the full stack runs
  at about 3× real time headless. Most of that time is small-array NumPy
  overhead in the polygon geometry, not physics.
