# Humanoid Teleop

A simulated humanoid robot that a person controls with their body. A camera
watches the operator, and the robot works out what they *mean*: look over
there, point at that, walk forward. It then does it under real physics.

![A scripted operator (inset) points, crouches, walks and turns; the robot follows under torque control](docs/images/demo.gif)

The operator in this clip is the synthetic stick figure the tests use (see
[Running it](#running-it)). The clip is
`python -m humanoid_teleop render --teleop synthetic:scenario --duration 58`
cut down to five segments.

## Results

All in simulation, measured against the simulator's ground truth. Each
links to how it was measured.

| What | Result |
|---|---|
| Hand tracking, upper-body teleoperation on synthetic operators | 3–6 mm median, 32 mm on a brisk arm swing ([retargeting](docs/retargeting.md)) |
| Walking: 19 commands and operator motions, 60 s each | none fell on ground truth. On the EKF's estimate, 120 of 152 runs (each case with 8 sensor-noise seeds) survive: straight walking almost always, turning and running in 3–6 of 8 ([locomotion](docs/locomotion.md), [estimation](docs/estimation.md)) |
| Largest recoverable 100 ms push, capture-point balance vs stiff joint PD | 89 vs 56 N forward, 66 vs 38 N backward ([experiments](docs/experiments.md)) |
| State estimate from noisy encoders, IMU and foot force sensors | standing: 0.12° tilt, 1 mm, 4 mm/s; after walking 2–3 m: up to 9 cm drift ([estimation](docs/estimation.md)) |
| Intent recognition on a labelled 58 s scripted operator | every settled frame right with clean or moderately noisy landmarks; pointing breaks at 30 mm noise ([intent](docs/intent.md)) |
| Recording and replay | bit-exact, live sessions included ([recording](docs/recording.md)) |
| Speed | 1.8× real time headless, pure Python |

## Why it's built this way

Copying a webcam skeleton onto a 3D character is a weekend project. Driving a
physically simulated robot is a different problem. The robot has a fraction
of the operator's joints and different limb lengths, it has torque limits, and
it falls over if its centre of mass leaves its feet. Its legs cannot copy
someone walking in place in front of a laptop either.

So the project is a small robotics stack rather than a puppet:

```text
human ─► pose estimation ─► filtering ─► skeleton ─► intent ─► retargeting / IK
                                                                   │
robot state ◄─ sensors ◄─ MuJoCo physics ◄─ joint torques ◄─ balance + locomotion
```

Each layer is its own package with typed inputs and outputs. Upper-body
teleoperation and standing balance are designed to work even if walking never
gets good, since walking is the hardest piece. The physics engine is the only
authority on where the robot is. Controllers request torques; nothing
teleports the robot into a pose.

## How it's built

- **Robot:** the 29-DOF Unitree G1 from MuJoCo Menagerie. It has real masses,
  inertias, joint ranges and torque limits, and it is small enough
  (1.32 m, 33 kg) for classical balance control. On load, its built-in
  position servos are swapped for raw torque motors, so all control lives in
  this code. See [docs/robot_model.md](docs/robot_model.md).
- **Simulation:** MuJoCo 3.14 at 2 ms steps. A thin wrapper owns the engine
  and exposes torque commands, pushes, stepping and a ground-truth state
  snapshot. A motor model limits torque by joint speed, using Unitree's speed
  limits, on every physics step.
- **Control:** joint PD at 500 Hz under a capture-point (DCM) balance
  controller. The balance controller places the centre of pressure inside the
  support polygon through ankle torques. See [docs/control.md](docs/control.md).
- **Perception:** MediaPipe Pose behind the project's own pose types, a
  synthetic pose source with exact ground truth for testing, pluggable
  temporal filters, and a body-frame human skeleton with joint angles. See
  [docs/perception.md](docs/perception.md).
- **Teleoperation:** the operator's arm directions are replayed with the
  robot's own limb lengths, solved by damped-least-squares IK, and handed to
  the balance controller as rate-limited, gravity-compensated arm and waist
  targets. The legs stay with the balance and walking controllers. See
  [docs/retargeting.md](docs/retargeting.md).
- **Intent:** debounced, rule-based recognition of LOOK, POINT, REACH,
  CROUCH, WALK, RUN, TURN, STRAFE and STOP, plus a walking-in-place gait
  detector. It produces the locomotion command and the robot's crouch. See
  [docs/intent.md](docs/intent.md).
- **Locomotion:** a capture-point walking controller. It plans footholds
  along the commanded path and the capture point over them, moves each
  foothold by the predicted capture-point error, and drives the legs with IK
  plus contact-consistent torques. The operator's gait or the keyboard
  drives it. See [docs/locomotion.md](docs/locomotion.md).
- **Sensors and estimation:** noisy joint encoders, the pelvis IMU and foot
  force sensors, and an error-state EKF that rebuilds the robot's state
  from them. The controllers run on that estimate rather than on the
  simulator's state. See [docs/estimation.md](docs/estimation.md).
- **Recording and replay:** sessions are recorded as raw pose landmarks plus
  every input with the step it took effect at, and replay bit-exactly, live
  sessions included. See [docs/recording.md](docs/recording.md).
- **Views:** a third-person observer camera, and a camera in the robot's
  head that shows what it sees, side by side with the operator's video in
  split view. See [docs/views.md](docs/views.md).
- **Front end:** PySide6. The window draws frames and forwards clicks and
  contains no robotics logic.
- **Engineering:** typed YAML config with no defaults hidden in code, strict
  mypy, Ruff, and a pytest suite that needs no webcam or display. CI runs
  all of it (`scripts/check.sh`) on every push to `main`.

The design is described in [docs/architecture.md](docs/architecture.md).

## Status

Built milestone by milestone, and each milestone leaves a runnable system.

| # | Milestone | State |
|---|---|---|
| 1 | Physics sandbox: robot loads, falls, resets; third-person camera | **done** |
| 2 | Joint PD control, standing balance, push recovery | **done** |
| 3 | Human pose: webcam/video, MediaPipe, filtering, skeleton | **done** |
| 4 | Upper-body teleoperation (retargeting + IK) | **done** |
| 5 | Intent layer: look, point, reach, crouch, turn, walk, run | **done** |
| 6 | Locomotion: gait detection, footsteps, walking controller | **done** |
| 7 | Robot first-person and split views | **done** |
| 8 | Simulated sensors and state estimation | **done** |
| 9 | Deterministic recording and replay | **done** |
| 10 | Robustness experiments: latency, noise, dropouts | next |

## What Milestone 9 showed

A session can now be recorded and replayed without the camera, and the
replay is exact: every joint position and velocity matches the original
bit for bit. That includes live sessions, where the perception thread and
the UI's frame timing decide which pose the robot sees when. The recording
pins each input to the physics step it took effect at, and keeps the raw
landmarks rather than video (about 3 MB per minute).

Two latent nondeterminisms turned up on the way. The session polled the
operator at the start of each `advance` call, so the UI's uneven frame
chunks shifted when poses were taken. And a reset left the controllers of
other modes holding stale state. Both are fixed. A replay compares itself
with the recording and names the first step that differs, which makes it
a regression check for any later change.

## What Milestone 8 showed

![Walking in place on the estimate; the Estimation tab compares it with ground truth](docs/images/estimation_tab.png)

The robot no longer reads the simulator's state. It has noisy joint
encoders, the G1's pelvis IMU with drifting gyro biases, and foot force
sensors. An extended Kalman filter rebuilds its state from them, and the
balance and walking controllers run on that estimate unchanged. Standing,
the estimate is within 0.12° of tilt, 1 mm of position and 4 mm/s of
velocity. Walking 2–3 m, it drifts up to 9 cm and stays within 0.2° of
tilt. Walking on it is less robust than on ground truth, and a single run
hides how much: the walking-envelope experiment (19 commands and operator
motions, 60 s each) survives 18 of 19 with the default sensor-noise seed,
but 120 of 152 over 8 seeds. Straight walking holds in almost every run;
turning at 0.2–0.3 rad/s, running and the full scripted scenario fall in
2–5 of 8. A different CPU's rounding acts like a different seed, which is
how CI found it.

Almost every first version failed instructively:

- **Walking looked like tilt.** A filter that trusts the accelerometer for
  "down" reads the robot's own acceleration as leaning, and the robot leaned
  to match: 3–5° off, then over. The EKF sees tilt through the legs instead.
  A wrong tilt puts a planted foot, 0.7 m below, in the wrong place.
- **The gyro bias came out with the wrong sign.** Walking barely reveals the
  yaw-rate bias, so the filter blamed foot slip on it, and the heading
  drifted half a degree per second. Learning it while standing still fixed
  that. Learning all three axes that way didn't: the robot slowly tipping
  over looked like a pitch bias, and the filter let it tip further.
- **The IMU is 9 cm from the pelvis's origin.** Mixing its acceleration with
  leg odometry of the origin cost 3 cm/s of velocity error. That's enough to
  matter to a capture-point controller.
- **Isolating each piece found the faults.** Ground truth with one estimated
  quantity swapped in at a time showed which one broke walking, every time.

## What Milestone 7 showed

![Split view: the operator reaches, and the robot's head camera sees its own hand reach toward the table](docs/images/views_split.png)

The robot can see. A camera in its head shows the world from 1.23 m up,
next to the operator's video. When the operator reaches, the robot's own hand
comes into its view. When they look left, the robot's view turns left: the
G1 has no neck, so the camera rides on the torso, which the waist turns. The
window switches between the observer view, the robot's view and the split
layout with one key.

An empty floor makes for a dull first-person view, so the world gained a
table, a crate, a bin, a post and a ball, all solid. They sit off to the
sides; walk into one and it's a real collision.

The surprise was the cost of drawing a few markers:

- **A dozen debug markers cost more than a second camera.** The support
  polygon and footprints were drawn as translucent capsules, and under
  WSL's graphics translation each one costs a full draw call, about 3 ms.
  They took the third-person frame from 17 to 31 ms. As plain GL lines they
  cost nothing measurable, and the sandbox went from 0.85× to real time
  while walking. Split view, with two renders per frame, went from 0.65× to
  0.88×.
- **Rendering the robot's view every UI tick was wasted.** A camera has its
  own frame rate; the POV panel now redraws at 30 Hz.

## What Milestone 6 showed

![The operator walks in place; the robot walks forward, with its footholds drawn on the floor](docs/images/walking_operator.png)

The robot walks. Stepping in place walks it forward, faster with a faster
cadence. Turning the shoulders turns it, and stepping aside sidesteps. A raised
pair of hands brings it to a stop with its feet together, and it stands back up
under the standing balance controller. The keyboard drives it too. Its arms
keep following the operator throughout. Across 19 commands and operator
motions of 60 s each, it never fell. It walks up to 0.25 m/s forward,
0.15 m/s back and 0.1 m/s sideways, and turns at 0.3 rad/s.

The walking itself is textbook: footholds along the commanded path, a
capture-point plan over them, the foothold nudged by where the capture point
is heading, and torques that know the feet carry the weight. Most of the
work went into surviving an operator. In order of discovery:

- **The friction setting did nothing.** The robot model gives its feet
  priority 1 and friction 0.6, which overrides the floor's 1.0. An operator
  running in place spun the robot's feet on the floor until the floor got
  the higher priority.
- **One stance foot slipping started a feedback loop.** The controller still
  thought the foot was where it landed, so the pelvis lagged by the slip.
  The swing leg twisted to catch up, which slipped the stance foot further.
  Every turn command fell, except one lucky one that had passed the early
  tests. Reading the stance foot's actual heading ended it.
- **The operator's arm swing tipped the robot over.** The operator's arms
  swing at 0.9 Hz and the robot strides at 0.83 Hz. Their phases drift
  through every relation, and some of them push a turn over. Arm motion is
  now low-passed while walking: pointing passes, swinging mostly doesn't.
- **Results flipped with every parameter.** Near its limits, walking is
  chaotic, and a single test case is luck. Tuning moved to a fixed battery
  of 26 hard cases, from 19 to 24 survivors, and a wider experiment.

What it can't do: big asymmetric arm poses while walking (one arm out
sideways, or overhead while turning) can still tip it, and it only walks on
flat ground at one cadence. Details are in
[docs/locomotion.md](docs/locomotion.md).

## What Milestone 5 showed

![The operator points; the robot copies the arm and a ray shows where it points, while the intent panel reports POINT](docs/images/intent_point.png)

The robot now responds to what the operator means as well as how they move.
Walking in place produces a forward-velocity command from the step cadence;
turning the shoulders produces a yaw rate; stepping sideways strafes; both
hands up halts everything. Crouching lowers the robot 17 cm while it keeps
its balance. The robot couldn't walk yet, so locomotion commands were shown
but it held its stance, and the rest of the system didn't mind.

Each intent is a plain rule with thresholds in the config, so a decision can
be explained by reading one line. To measure them, I scripted a 58 s operator
who does every intent in turn, with labels. With clean or moderately noisy
landmarks, every settled frame has exactly the right intents, and nothing
fires that shouldn't, except a brief REACH as an arm rises to point. At 30 mm
of noise, pointing breaks: a held hand looks like it's moving.

Things that went wrong on the way:

- **Walking looked like reaching.** The arm swing of a normal gait brings the
  hand in front of the shoulder, which was the definition of REACH.
- **STOP looked like pointing.** Two straight arms held still overhead are
  exactly a point, twice.
- **A still hand looked like it was moving.** Differentiating noisy positions
  frame to frame gave 0.3 m/s for a hand at rest. Measuring displacement over
  0.3 s fixed it.
- **The crouch limit wasn't the knees.** At a 0.9 rad bend the robot fell
  because the ankle ran out of range to keep the foot flat, so 0.7 rad is
  the floor.

## What Milestone 4 showed

![Sandbox teleoperated by the sign-language clip: the robot raises its right arm like the signer, balance stays STABLE](docs/images/teleop_signer.png)

The robot now copies the operator's arms and turns its torso when they look
around, while standing on its own. On synthetic operators the hands track
within 3–6 mm (median), and 32 mm on a brisk arm swing, where 30 Hz camera
updates limit it. Nothing falls, and the arms never touch the body.

None of that worked the first time; the first end-to-end run had 190 mm
errors. In order of discovery:

- **Hands hit the hips.** The G1's arms are short and hang beside wide hip
  links, where a human hand clears the thigh. Goals are now pushed out of
  boxes built from the hips' collision geometry.
- **The arm flipped between IK solutions every frame.** The boxes pushed a
  goal out of whichever face was nearest, so a passing hand jumped from
  "in front of the hip" to "beside it", and the IK followed onto another
  branch: 188° in one frame. Each box now has one fixed exit direction.
- **A rest-pose correction pointed the arms into the chest.** One sign was
  wrong in a rotation. The contact log found it in seconds.
- **The IK fought itself.** Its posture term leaked into the task near a
  straight arm, and its step clipping made it oscillate. Each was fixed by
  doing the textbook thing exactly (null-space projection with a true
  pseudo-inverse, uniform step scaling).
- **The window ran at 0.6× real time, and not because of physics.** WSL's
  graphics path spends 53 ms drawing the G1's 393k triangles with shadows and
  reflections, 17 ms without. They're now off by default.
- **The test suite once hung forever.** A MediaPipe model nobody closed was
  finalized by the garbage collector mid-test and deadlocked. Everything that
  opens a model now closes it.

## What Milestone 3 showed

![Pose window on a CC0 sign-language clip: upper-body skeleton, joint angles, pipeline stats](docs/images/pose_signer.png)

A camera, a video file, a folder of images or a synthetic figure goes in, and
a normalized skeleton comes out: body-frame positions, the person's own
proportions, and joint angles with "not observable" where the camera can't
tell. Processing takes about 11 ms per frame on the CPU, at 30 fps. Nothing is
connected to the robot yet.

Most of the design came from the test footage:

- **The first real clip produced no skeleton at all.** The signer is filmed
  from the waist up, and the body frame needed the hips. Since that's exactly
  how someone sits in front of a webcam, there is now an upper-body mode.
  Its frame comes from the shoulder line and the camera's vertical, and it
  reports torso pitch as unknown instead of guessing.
- **An arm raised 150° sideways read as "flexion 180°".** Splitting a
  direction into forward and sideways angles breaks above the shoulder.
  Shoulders now report elevation and the plane of the raise.
- **The textbook filter setting lagged 90 ms.** MediaPipe's landmarks turned
  out to jitter only about 1 mm on clean video. Measured against ground truth
  at several noise levels, the common One Euro setting was worse than no filter
  on moving limbs. The new default cuts jitter 2–3× at webcam-like
  noise for at most 20 ms of lag
  ([docs/experiments.md](docs/experiments.md#filter-trade-off-milestone-3)).
- **A "jumping jack" clip from Wikimedia turned out to be an ant.** It is now
  the no-person test case.

The synthetic figure checks every angle to 1e-6°, and the real clips check the
behaviour: the signing arm stays bent and raised, and the squat's knee goes
from 5° to over 70° and back.

## What Milestone 2 showed

![The sandbox mid-recovery: a 55 N backward push has saturated the centre of pressure at the heels](docs/images/sandbox_balance.png)

The robot stands under three interchangeable controllers. The question was
how much a real balance controller buys over just holding every joint stiff.

| Push (100 ms on the torso) | stiff joint PD | capture-point balance |
|---|---|---|
| forward | 56 N | **89 N** |
| backward | 38 N | **66 N** |
| sideways | 112 N | 122 N |

Forward, the balance controller reaches 96 % of the theoretical limit for an
ankle-only strategy, m·ω·d ≈ 9.3 N·s. Sideways it adds little, and it can't
add much: each foot is 6 cm wide, so ankle roll barely moves the centre of
pressure, and the stance width does most of the work. (Re-measured in
Milestone 6, after a fix gave the feet the configured friction.) Backward is
25 % short of theory, which I haven't fully explained (see
[docs/experiments.md](docs/experiments.md)).

The controller also predicts falls. Once the capture point leaves the support
polygon it reports FALLING, about 0.6 s before the body actually falls. A
stepping controller will need that warning.

Some things broke along the way:

- **The stiff-joint baseline couldn't stand at first.** Two ankles at
  100 N·m/rad fell backward. An inverted pendulum on stiff ankles needs more
  than m·g·h ≈ 230 N·m/rad. Then the knees sagged under load, the trunk tipped
  back, and the sag fed itself. Joint stiffness alone stands only once it
  beats gravity in every joint of the chain.
- **The motors were too strong.** In Milestone 1 a forearm reached 44 rad/s;
  the real motor tops out at 37. A torque-speed curve now runs every physics
  step, on the physics side, so no controller can cheat it.
- **Balance control first ran at 1.9× real time, and physics wasn't the
  bottleneck.** MuJoCo took 5 % of the time. The rest went to Python loops in
  the support-polygon geometry, run at 500 Hz. Vectorizing them brought the
  stack to 3× real time.

## What Milestone 1 showed

![Passive G1 collapsing](docs/images/sandbox_falling.png)

With zero torque the robot folds at the hips and is down in about 0.6 s. Once
it settles, the floor carries 327.1 N, which is m·g for 33.34 kg. The tests
pin down the physics this way rather than just checking that nothing crashes:

- Free fall matches the integrator's exact discrete solution.
- Every one of the 29 actuators pushes its joint the commanded way.
- Torque commands saturate at the vendor limits.
- Reset is exact, and two runs are bit-identical.
- Mid-air joint torques can't move the centre of mass sideways, up to the
  integrator's first-order error, which halves when the timestep halves.

Some things broke along the way:

- **The free-fall test came out one step short.** After a physics step,
  MuJoCo's centre of mass and contact data still describe the state before
  that step. State snapshots now refresh those quantities first.
- **The forearm went 16° through its joint limit.** MuJoCo's default limit
  constraint is soft, and the G1's forearm is light and fast. Making the limit
  as stiff as the solver allows fixed that, but then the fallen robot
  slowly crept across the floor. The setting that works is in between, and it
  matches what Menagerie tuned for hardware transfer.
- **The fall flag said "upright" while the robot was jackknifed.** The pelvis
  was still 0.63 m up but pitched 90°. Falls are now detected by height or
  tilt.

## Running it

Install [uv](https://docs.astral.sh/uv/), run `uv sync`, then
`uv run python -m humanoid_teleop sandbox`. Commands, checks and platform
notes (including WSL and ROS environment quirks) are in
[docs/running.md](docs/running.md).

## Known limitations

- Intent rules are tuned on a synthetic operator and two short clips, not
  yet on a live person. Gait detection needs the legs in view and takes about
  a second to start.
- Teleoperation drives arms and waist only: no hand orientation or grasping,
  and no head pitch (the G1 has no neck).
- Perception tracks one person, and depth (toward or away from the camera) is
  its least reliable axis. The live path has run against a real webcam
  (streamed from Windows into WSL at 13 fps), but its end-to-end latency
  hasn't been measured.
- Standing balance uses ankle torques only: no hip strategy, and a push
  while standing isn't answered with a step. Stepping exists only while
  walking.
- Walking is slow (0.25 m/s at most), fixed in cadence and flat-footed, on
  flat ground. Turning allows only slow forward walking. Big asymmetric arm
  poses while walking can tip the robot over.
- Controllers run on an estimate from simulated sensors, which drifts in
  heading and position as the feet slip. It assumes flat ground at z = 0.
  Walking while turning or running falls in a quarter to half of one-minute
  runs on it (depending on the noise seed), against none on ground truth, and
  walking fails at 3× sensor noise.
- The motor model is a linear torque-speed curve with an assumed knee. There
  are no current dynamics or gearbox friction.
- The 29-DOF G1 has rigid hands, and its feet touch the ground through eight
  contact points.
- The pure-Python control loop, estimator included, runs at about 1.8× real
  time headless. In split view the sandbox draws two views
  per frame and walks at about 0.88× real time on WSLg.
- The head camera is colour only, with no noise or depth, and turns only
  with the waist (no neck).

More detail is in [docs/control.md](docs/control.md),
[docs/locomotion.md](docs/locomotion.md) and
[docs/robot_model.md](docs/robot_model.md).

## License

MIT for this project's code. The Unitree G1 model is BSD-3-Clause (Unitree
Robotics), vendored from MuJoCo Menagerie.
