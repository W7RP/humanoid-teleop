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
| `uv run python -m humanoid_teleop sandbox` | Qt window: third-person view, start/pause/reset, speed, robot status |
| `uv run python -m humanoid_teleop viewer` | MuJoCo's native viewer. Double-click a body, then Ctrl + right-drag to push it |
| `uv run python -m humanoid_teleop headless --duration 4` | No graphics: runs as fast as possible and logs base height, tilt, ground force and the fall flag |
| `uv run python -m humanoid_teleop snapshot --time 1.0 --output out.png` | Simulates to the given time and saves the third-person view |
| `uv run python -m humanoid_teleop info` | Prints the robot's joints, ranges and torque limits |

In Milestone 1 the robot has no controller. It starts in the standing
keyframe with zero joint torque and collapses under gravity, which is the
expected behavior. Reset restores the standing pose.

## Checks

```bash
scripts/check.sh          # ruff format --check, ruff check, mypy --strict, pytest
scripts/check.sh -k fall  # extra arguments go to pytest
```

The tests need no webcam or display. Qt runs on its `offscreen` platform.
Rendering tests skip themselves if no OpenGL context can be created.

## Platform notes

- **Offscreen rendering backend.** MuJoCo picks its GL backend from
  `MUJOCO_GL`, defaulting to GLFW. Under WSLg, GLFW works (through Mesa's
  D3D12 driver) and `MUJOCO_GL=egl` fails, because WSL exposes no EGL device.
  On a headless Linux server with an NVIDIA driver, `MUJOCO_GL=egl` is the
  usual choice.
- **Native viewer on WSLg.** Closing MuJoCo's `launch_passive` viewer under
  WSLg can raise an X `BadDrawable` (MIT-SHM) error and hang or dump core.
  This happens with a bare MuJoCo example too, so it is upstream and not
  caused by this project. The Qt sandbox is unaffected.
