# Architecture

## Target pipeline

The finished system is a chain of independent layers. Each one consumes the
previous layer's output type and knows nothing about the layers beyond it:

```text
 webcam / video ─► perception ─► temporal ─► human skeleton ─► intent ─┬─► upper-body targets ─┐
                   (MediaPipe)    filter     (normalized)              └─► locomotion command ─┤
                                                                                               ▼
   robot state ◄─ sensors ◄─ MuJoCo physics ◄─ joint torques ◄─ balance / motion ◄─ retargeting + IK
       │                                                         controller
       └─► state estimation ─────────────────────────────────────────┘
```

Planned package layout (packages are created when their milestone starts):

| Package | Responsibility | Milestone |
|---|---|---|
| `common/` | config schema, errors, logging, rigid-body math | 1 |
| `simulation/` | robot model loading, world composition, physics stepping, ground-truth state | 1 |
| `visualization/` | offscreen rendering, cameras, Qt front end | 1 (third person), 7 (first person) |
| `app/` | wiring: sessions, real-time pacing, entry points | 1 |
| `control/` | joint PD/torque control, standing balance | 2 |
| `perception/` | video sources, MediaPipe wrapper, synthetic poses, temporal filters | 3 |
| `motion/` | human skeleton normalization (3); gait detection and intent (5, 6) | 3, 5, 6 |
| `kinematics/` | robot forward kinematics, Jacobians, gravity torques (own MuJoCo data) | 4 |
| `retargeting/` | human-to-robot mapping, inverse kinematics, upper-body teleop | 4 |
| `locomotion/` | footstep planning, gait controller | 6 |
| `estimation/` | state estimation from simulated sensors (`simulation/sensors.py`) | 8 |
| `recording/` | session record and deterministic replay | 9 |

## What exists (Milestones 1–9)

```text
__main__.py (CLI)            experiments/push_recovery.py
   │                                  │
   ▼                                  ▼
app/application.py ──► app/session.py ──► app/control_loop.py ──► control/controller.py
   │                      │                     │ sense
   │                      │                     ▼
   │                      │      app/state_provider.py ──► simulation/sensors.py
   │                      │                            └──► estimation/state_estimator.py ──► estimation/ekf.py
   │                      │   │   │                                   │
   │                      │   │   └──► app/realtime.py                ├──► control/balance.py ──► control/support.py
   │                      │   └──► visualization/cameras.py           ├──► control/joint_controller.py
   │                      │                                           └──► locomotion/gait_controller.py
   │                      │                                                 ├──► footstep_planner.py, trajectory_generator.py
   │                      │                                                 ├──► leg_kinematics.py ──► retargeting/ik.py
   │                      │                                                 └──► wrench.py ──► kinematics/robot_model.py
   │                      │        visualization/overlays.py (head camera: environment.py, views.md)
   │                      ▼
   │               simulation/mujoco_sim.py ──► simulation/actuators.py (motor model)
   │                      │                ──► simulation/robot.py
   │                      └──► simulation/environment.py
   ▼
visualization/ui/main_window.py ──► ui/views.py, ui/balance_view.py, ui/status_format.py, ui/drive_keys.py

common/{config, types, joint_rules, errors, logging, math, paths}   ◄── used by all of the above
```

The human side (Milestone 3) is a separate chain
([perception.md](perception.md)); Milestone 4 connects it to the robot's
upper body through `app/teleop_input.py` and `retargeting/`
([retargeting.md](retargeting.md)):

```text
__main__.py pose ──► app/application.py ──► app/perception_runner.py (thread)
                                                  │
                                                  ▼
                                        app/perception_pipeline.py
                          ┌───────────────────────┼─────────────────────────┐
                          ▼                       ▼                         ▼
   perception/pose_source.py ◄─ video_source.py   perception/temporal_filter.py   motion/normalization.py
                     ▲          pose_estimator.py (MediaPipe)                  motion/human_skeleton.py
                     └───────── synthetic.py
visualization/ui/pose_window.py ──► ui/skeleton_view.py, ui/pose_format.py, visualization/pose_overlay.py
```

### Dependency rules

- `common` depends on nothing in the project. It holds the data types that
  cross layers: `RobotDescription`, `RobotState` and `FootState`.
- `simulation` depends only on `common`. It knows nothing about cameras, UI or
  controllers.
- `perception` depends only on `common` and never mentions the robot.
  MediaPipe types stay inside `perception/pose_estimator.py`; everything else
  sees the project's own `PoseFrame`.
- `motion` depends on `common` and `perception.pose_types`. Intent
  recognition lives here and runs inside the perception pipeline; its output,
  the `LocomotionCommand`, is a `common` type, so the walking controller
  takes it without importing the motion layer.
- `estimation` depends on `common`, `kinematics` and the `SensorReadings`
  type. It turns sensor readings into a `RobotState`, the same type the
  simulator produces, so controllers can't tell which they were given.
  `simulation/sensors.py` is the only place sensor data is read from MuJoCo.
- `recording` depends on `common` and the perception types. It defines the
  file format, collects a session (`SessionRecorder`) and feeds one back
  (`ReplayTeleopInput`). The session calls the recorder; `app/replay_session.py`
  builds a session that replays. Every input that changes the simulation goes
  through a recorded session method, which is what makes replays exact
  ([recording.md](recording.md), [ADR 0001](adr/0001-recording-format.md)).
- `control` depends on `common` and `kinematics`. Controllers take a
  `RobotState` (and optionally a `TeleopCommand` and a `LocomotionCommand`)
  and return torques. They never touch the simulation, so in Milestone 8 the
  state can come from an estimator instead without changing them.
- `kinematics` uses MuJoCo the way real robot software uses Pinocchio or RBDL:
  as a library over the robot description, with its own `MjData`. Each user
  (IK, gravity compensation) gets its own instance, so they never share mutable
  state with each other or with the simulation.
- `retargeting` depends on `common`, `kinematics` and `motion`, and produces
  joint targets. It knows nothing about balance or the simulation.
- `locomotion` depends on `common`, `kinematics` and the IK solver in
  `retargeting`. It turns a `LocomotionCommand` and a `RobotState` into leg
  targets, gains and feedforward torques. `control` owns it (the balance
  controller hands the legs to it while walking), never the reverse.
- `visualization.cameras` and `visualization.overlays` read `MjData` and the
  balance assessment, but never write physics state.
- `visualization.ui` holds no robotics logic. Each timer tick it tells the
  session how much wall time passed, then draws what the session returns.
  Status text is built by `status_format.py`, a pure function that is tested
  without Qt.
- `app` composes the layers. `ControlLoop` is the one place where sensing,
  control and actuation meet.

The config schema lives in `common/config.py`, not in `app/`, so the
simulation layer can take its typed config sections without importing from
the application layer that sits above it.

## One simulation tick

```text
Qt timer (60 Hz) ─► MainWindow._on_tick(wall_dt)
                      └─► SimulationSession.tick(wall_dt)
                            ├─ RealTimeStepper.steps_for(wall_dt) ─► n   (n ≤ max_steps_per_frame)
                            └─ ControlLoop.run(n): repeat n times
                                  every control period (500 Hz = every step):
                                      readings = sensors.read()  (noise, biases)
                                      estimate = estimator.update(readings)
                                      state = estimate, or sim.state() (state_source)
                                      output = controller.compute(state, teleop, locomotion)  ─► torques, balance, walking
                                      sim.set_joint_torques(output.torques)
                                      session monitor: fall / status transitions, recovery timing
                                  sim.step():  motor torque-speed limit, external pushes, mj_step (2 ms)
                            (with teleop: before each control period, poll the pose source;
                             a new skeleton -> retarget + IK -> TeleopCommand, intent -> LocomotionCommand;
                             a held drive key replaces the LocomotionCommand)
                      └─► render the views on screen (view mode): third person + markers,
                          head camera (POV panel at its own 30 Hz) ─► QImage
                      └─► SessionStatus ─► status panel, top-view support polygon
```

Commands such as `headless` and the experiments call `advance(n)` directly,
so they run as fast as the CPU allows: about 30× real time with the passive
controller, 3× with the balance controller, whose pure-Python geometry
dominates the cost, and 2.4× while walking, where leg IK is the largest
share.

## Design decisions

**MuJoCo is the only authority on physical state.** `MujocoSimulation`
exposes torque commands and time stepping. The only operations that write
pose directly are `reset()` (restore a keyframe) and `place_base()`, which is
for test and experiment setup only. Nothing teleports the robot during
control.

**Control happens in the project's code, not inside the engine.** Actuators
are pure torque motors (see [robot_model.md](robot_model.md)). The PD loop
and balance controller are ordinary, testable Python, so the sensing latency,
noise and saturation they suffer can be injected and measured later. The
controllers are described in [control.md](control.md).

**Hardware limits live on the physics side.** The motor torque-speed envelope
is applied in `MujocoSimulation.step`, every physics step. A controller can
ask for anything; the motors deliver what they physically can. External pushes
also enter there, through MuJoCo's applied-force array, for a fixed number of
steps.

**Consistent state snapshots.** After `mj_step`, MuJoCo has already integrated
`qpos`/`qvel`, but derived quantities (`subtree_com`, contacts, constraint
forces) still describe the state *before* that integration. This first showed
up as a free-fall test that came out one step short. `state()` therefore runs
`mj_forward` when anything changed since the last evaluation. This recomputes
derived quantities without touching the trajectory, and a test checks that
reading the state does not perturb it.

**Configuration is data.** All tunables live in `config/default.yaml`. The
typed dataclasses in `common/config.py` declare structure only, with no
default values. Loading rejects unknown keys (typos), missing keys and wrong
types. Relative paths resolve against the config file's directory.

**Perception runs on its own thread and keeps only the latest result.** Pose
estimation takes about 10 ms per frame, and a webcam produces frames whether or
not anyone is ready for them. `PerceptionRunner` runs the pipeline on a
background thread and publishes only the newest result, so consumers never
work through a backlog of stale poses. Recorded sources are paced to their own
timestamps, so a video plays at real speed. Its smoothed statistics (frame
rate, processing time, latency, detection rate) are the perception metrics
shown in the UI.

**Two ways to feed operator poses.** Live, a perception thread publishes
the newest pose and the session uses whatever is newest when it looks, as on a
real robot. Headless and in tests, `SimClockTeleopInput` steps the pose source
in simulated time: a pose stamped t is consumed when the simulation reaches
t. A recorded run then gives bit-identical robot motion regardless of CPU
speed, which Milestone 9 (record and replay) relies on.

**Resources are closed explicitly.** A MediaPipe landmarker left to the
garbage collector finalizes on whichever thread collects it and can deadlock
there; this hung the test suite once. Sessions close their pose source,
runners close their pipelines, and tests close what they open.

**Graceful degradation.** Intents that need a missing capability are still
recognized and shown; the robot falls back to what it can do. In a mode that
can't walk (posture), or with `locomotion.enabled: false`, locomotion
commands are shown but the robot holds its stance and the UI says so.
Teleoperation of the arms never depends on walking. Gait needs the legs in
view, and at a desk the intent panel says it can't see them instead of
guessing.

**One source drives the legs.** A held drive key (or `session.drive()`)
overrides the operator's gait. Releasing it hands control back. The status
panel says who is driving, so a surprising step always has a visible cause.

**Real-time pacing drops backlog, never bursts.** `RealTimeStepper` carries
fractional steps between frames, so simulated time tracks wall time × speed.
If the host falls behind, it runs at most `max_steps_per_frame` steps and
discards the rest. The simulation slows down instead of freezing the UI while
it catches up.

## Physics notes

**Integrator.** The model uses MuJoCo's `implicitfast` integrator at
dt = 2 ms, as Menagerie authored it. It is semi-implicit Euler with implicit
joint damping: velocity is updated first, then position with the new velocity.
From rest under gravity, after N steps:

$$ \Delta z = g\,\Delta t^2 \frac{N(N+1)}{2} = \tfrac12 g t^2 + \tfrac12 g\,t\,\Delta t $$

The free-fall test checks this exact discrete form to 1e-9.

**Momentum conservation.** In flight, joint torques are internal forces and
cannot move the centre of mass horizontally. The first-order integrator
leaves an O(Δt) error. With large random torques for 0.2 s, the COM drifts
8.4 mm at 2 ms and 4.1 mm at 1 ms, while RK4 at 2 ms gives 0.014 mm. The test
asserts the halving, which is what conservation looks like for a first-order
method. A test with a fixed tolerance would only measure the integrator.

**Ground reaction force.** For every contact involving the floor,
`mj_contactForce` returns the force in the contact frame (normal, tangent 1,
tangent 2), and it acts on `geom2` along +normal. With the contact frame's
rows as the axes `R`:

$$ F_\text{world} = \pm R^\top f_\text{contact} $$

The sign is `+` when the floor is `geom1`. Summed over contacts, this gives
the net force of the floor on the robot. At rest it equals m·g to within
0.1 % (327.1 N for 33.34 kg).

**Tilt.** For base orientation quaternion q = (w, x, y, z), the angle between
the body z-axis and world z is

$$ \theta = \arccos\big(R_{33}\big) = \arccos\big(1 - 2(x^2 + y^2)\big) $$

It ignores yaw, as a tilt measure should.

**Fall flag.** The robot counts as fallen if the pelvis is below 0.45 m or
tilted more than 60° (both configurable). Height alone missed the robot
jackknifing at the hips, with the pelvis still 0.63 m up but pitched 90°.
This is a ground-truth label for tests and display, not a balance controller
input. The controller's own prediction is the FALLING status (capture point
outside the support polygon), which comes about 0.6 s earlier.
