# Humanoid Teleop

A simulated humanoid robot that a person controls with their body. A camera
watches the operator, and the robot works out what they *mean*: look over
there, point at that, walk forward. It then does it under real physics.

![The sandbox: a passive G1 collapsing under gravity](docs/images/sandbox_falling.png)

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
  and exposes torque commands, stepping and a ground-truth state snapshot.
- **Front end:** PySide6. The window draws frames and forwards clicks and
  contains no robotics logic.
- **Engineering:** typed YAML config with no defaults hidden in code, strict
  mypy, Ruff, and a pytest suite that needs no webcam or display.

The design is described in [docs/architecture.md](docs/architecture.md).

## Status

Built milestone by milestone, and each milestone leaves a runnable system.

| # | Milestone | State |
|---|---|---|
| 1 | Physics sandbox: robot loads, falls, resets; third-person camera | **done** |
| 2 | Joint PD control, standing balance | next |
| 3 | Human pose: webcam/video, MediaPipe, filtering, skeleton | |
| 4 | Upper-body teleoperation (retargeting + IK) | |
| 5 | Intent layer: look, point, reach, crouch, turn, walk, run | |
| 6 | Locomotion: gait detection, footsteps, walking controller | |
| 7 | Robot first-person and split views | |
| 8 | Simulated sensors and state estimation | |
| 9 | Deterministic recording and replay | |
| 10 | Robustness experiments: latency, noise, dropouts | |

## What Milestone 1 showed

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

- There is no controller yet (Milestone 2), so the robot can only fall.
- Actuators are ideal torque sources with a fixed limit. There is no
  torque-speed curve or motor dynamics.
- The 29-DOF G1 has rigid hands, and its feet touch the ground through eight
  contact points.

More detail is in [docs/robot_model.md](docs/robot_model.md).

## License

MIT for this project's code. The Unitree G1 model is BSD-3-Clause (Unitree
Robotics), vendored from MuJoCo Menagerie.
