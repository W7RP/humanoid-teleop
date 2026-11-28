# Running it

## Requirements

- Linux (developed on WSL2 / Ubuntu 22.04 with WSLg) or another platform
  supported by MuJoCo and Qt 6
- [uv](https://docs.astral.sh/uv/). It installs Python 3.12 and every
  dependency into `.venv`, and needs no system Python packages.
- An OpenGL-capable display for the interactive views. Tests and the
  `headless` command need none.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh    # if uv is not installed
uv sync                                            # create .venv from uv.lock
```

> **ROS 2 users:** a sourced ROS environment prepends Python 3.10 packages to
> `PYTHONPATH`, and they leak into the 3.12 venv. Run commands with
> `env -u PYTHONPATH uv run ...`, or use `scripts/check.sh`, which clears it.

## Commands

All commands take `--config path/to/config.yaml` (default
`config/default.yaml`) and `--log-level DEBUG|INFO|...`.

| Command | What it does |
|---|---|
| `uv run python -m humanoid_teleop sandbox [--teleop SOURCE]` | Qt window: third-person view with balance markers, start/pause/reset, speed, controller mode, push buttons, robot status and a top view of the support polygon |
| `uv run python -m humanoid_teleop viewer` | MuJoCo's native viewer, running the configured controller. Double-click a body, then Ctrl + right-drag to push it |
| `uv run python -m humanoid_teleop headless --duration 10 [--teleop SOURCE]` | No graphics: runs as fast as possible and logs height, tilt, ground force, balance status, stability margin and, with teleop, the hand errors. The pose source is stepped in simulated time, so runs are reproducible |
| `uv run python -m humanoid_teleop.experiments.intent_accuracy` | Intent recognition accuracy on a labelled scripted operator, at several noise levels (a few seconds) |
| `uv run python -m humanoid_teleop.experiments.teleop_tracking` | Hand-tracking accuracy of upper-body teleoperation per synthetic motion (about 20 s) |
| `uv run python -m humanoid_teleop.experiments.estimation_accuracy` | Estimated state against ground truth, closed loop, at sensor noise 0×/1×/3× (about 30 s on 16+ cores) |
| `uv run python -m humanoid_teleop.experiments.walking_envelope [--no-envelope] [--state-source ground_truth] [--seeds N]` | Walking survival and velocity tracking for 19 commands and synthetic operators, 60 s each, in parallel (about 1 min on 16+ cores). `--seeds N` repeats every case with sensor-noise seeds 0..N-1 and reports survival counts; each worker takes about 0.7 GB, so cap `--workers` to fit memory |
| `uv run python -m humanoid_teleop sandbox --record` / `headless --record` | Record the session (saved under `recordings/` when the window closes or the run ends); see [recording.md](recording.md) |
| `uv run python -m humanoid_teleop replay DIR [--headless]` | Play a recording back in the sandbox, or headless as a check (exit 0 only if it reproduces exactly) |
| `uv run python -m humanoid_teleop snapshot --time 1.0 --output out.png [--view first]` | Simulates to the given time and saves the third-person view, or with `--view first` the robot's head camera |
| `uv run python -m humanoid_teleop render --teleop SOURCE --duration 58 --output out.mp4 [--start S] [--fps 30]` | No window: teleoperates from the source in simulated time and saves the third-person view with the operator inset and active intents, as MPEG-4 Part 2 (convert to H.264 for browsers). `synthetic:scenario` rendered in about a minute for the README's clip |
| `uv run python -m humanoid_teleop info` | Prints the robot's joints, ranges and torque limits |
| `uv run python -m humanoid_teleop.experiments.push_recovery` | Push-recovery experiment (about 1 min). Add `--output outputs/push.csv` to save the table |
| `uv run python -m humanoid_teleop fetch-models` | Download the MediaPipe pose model (9 MB) and verify its checksum. Needed once, for anything that uses a camera or video |
| `uv run python -m humanoid_teleop pose [--source SPEC] [--filter KIND]` | Human-pose window: video with skeleton overlay, body-frame skeleton, joint angles, pipeline stats. `SPEC` is `webcam:N`, a video file, an image folder, a stream URL or `synthetic:<motion>` |
| `uv run python -m humanoid_teleop pose --headless --source SPEC --max-frames N` | The same pipeline without a window; logs angles and throughput |
| `uv run python -m humanoid_teleop.experiments.filter_tradeoff` | Jitter-versus-lag comparison of the temporal filters (a few seconds) |

The robot starts in the standing posture under the controller named by
`control.mode` (default `balance`). In the sandbox:

- **View** (or the V key) switches between 3rd person, 1st person (the
  robot's head camera) and Split: third person above, the operator video and
  the robot's POV below. `viewer.view` sets the starting mode. The POV shows
  no markers: it is what the camera sees.
- **Controller** switches live between `passive` (zero torque: it falls),
  `posture` (stiff joint PD) and `balance` (capture-point balance).
- **Push** applies a 100 ms horizontal force to the torso in the chosen
  direction. 40 N is recoverable in every direction; 250 N is not.
- **Markers:** green is the COM projected on the floor, orange the capture
  point (DCM), blue the commanded centre of pressure, and white the support
  polygon. The same items appear in the top view. A ring at the top-view edge
  means that point is off-screen in that direction.
- **Teleop** (with `--teleop SOURCE`, e.g. `synthetic:wave`, a video file or
  `webcam:0`): the robot's arms and waist follow the operator. The operator
  video with its skeleton appears under the robot view, and the checkbox
  switches teleoperation off (the arms ease back to posture).
- **Operator intent** (with `--teleop`): the panel beside the operator video
  shows the active intents, gait (cadence, phase, swing leg), the locomotion
  command, what each arm is doing, crouch depth and calibration. Try
  `--teleop synthetic:scenario`, a 58 s scripted operator who does every
  intent in turn. Crouching lowers the robot; walking in place walks it,
  turning the shoulders turns it, stepping aside sidesteps, and both hands
  up stops it.
- **Drive keys:** click the robot view, then hold W/S (forward/back), A/D
  (sideways) or Q/E (turn). A held key overrides the operator; releasing all
  keys stops the robot, or hands it back to the operator. The status panel
  shows the walking phase, who is driving, the executed command (orange
  when clamped to the envelope) and the step count. Walking needs the
  `balance` controller. The 3D view draws the committed footholds in grey
  and the swing foot's target in yellow.
- **Record** resets the robot and records until pressed again; the recording
  is saved under `recordings/` with the UTC time as its name. While a
  recording plays back, the controls that would change it are disabled.
- **Controllers see** chooses what the controllers are given: the state
  estimated from the simulated sensors (default) or the simulator's ground
  truth. **Sensor noise** scales every sensor noise and bias term (0× to 10×).
  The **Estimation** tab beside Robot status compares the estimate with the
  truth: tilt and heading error, position drift, COM velocity error, contact
  flags, the learned gyro bias and raw sensor readings.
- **Balance** reads STABLE, RECOVERING, FALLING (the capture point has left the
  support polygon, so the robot can't recover without stepping), FALLEN, or
  WALKING. While walking, the COM and DCM errors are against the gait's
  references, and a negative stability margin in single support is normal.

## Checks

```bash
scripts/check.sh          # ruff format --check, ruff check, mypy --strict, pytest
scripts/check.sh -k fall  # extra arguments go to pytest
```

The tests need no webcam or display. Qt runs on its `offscreen` platform.
Tests marked `mediapipe` run the real pose model on the clips in
`tests/fixtures/media/`, and skip themselves if `fetch-models` hasn't been run.
Rendering tests skip themselves if no OpenGL context can be created.

## Platform notes

- **Dropdown lists under WSLg.** WSLg's Wayland compositor misplaces Qt's
  popup windows: combo-box lists opened behind the window and could not be
  reopened. Under WSL the app asks Qt for X11 first (`QT_QPA_PLATFORM=
  "xcb;wayland"`, unless you set it), which needs `sudo apt install
  libxcb-cursor0`; without that package Qt falls back to Wayland.
- **Webcams.** See [perception.md](perception.md#webcams-under-wsl2): usbipd
  works but is slow; a small bridge streams the camera from Windows instead.

- **Rendering speed under WSLg.** The G1's 393k-triangle meshes make each
  render pass expensive through WSL's D3D12 driver: 53 ms per frame with
  shadows and floor reflections, 17 ms without. They are off by default
  (`viewer.shadows`, `viewer.reflections`); with them on, the sandbox ran at
  0.6× real time. The sandbox draws about 16 frames per second while the
  physics keeps real time.
- **Webcams under WSL2.** WSL exposes no cameras until a USB camera is
  attached with usbipd-win; see [perception.md](perception.md#webcams-under-wsl2).

- **Offscreen rendering backend.** MuJoCo picks its GL backend from
  `MUJOCO_GL`, defaulting to GLFW. Under WSLg, GLFW works (through Mesa's
  D3D12 driver) and `MUJOCO_GL=egl` fails, because WSL exposes no EGL device.
  On a headless Linux server with an NVIDIA driver, `MUJOCO_GL=egl` is the
  usual choice.
- **Native viewer on WSLg.** Closing MuJoCo's `launch_passive` viewer under
  WSLg can raise an X `BadDrawable` (MIT-SHM) error and hang or dump core.
  This happens with a bare MuJoCo example too, so it is upstream and not
  caused by this project. The Qt sandbox is unaffected.
