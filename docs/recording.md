# Recording and replay

A session can be recorded and played back later without the camera, the
video or the pose model. With the same software and config, the replay
moves the robot exactly as the session did: every joint position and
velocity at every telemetry sample is bit-identical. That holds for live
sessions too, where perception runs on its own thread against the wall
clock.

## Use

```bash
uv run python -m humanoid_teleop sandbox --teleop webcam:0 --record   # saved when the window closes
uv run python -m humanoid_teleop headless --teleop synthetic:walk --duration 20 --record
uv run python -m humanoid_teleop replay recordings/20261005-184512            # in the sandbox window
uv run python -m humanoid_teleop replay recordings/20261005-184512 --headless # check: exit 0 if identical
```

The sandbox also has a Record button. Starting a recording resets the robot;
stopping it saves to `recording.directory` (default `recordings/`, which git
ignores), named by the UTC time. In replay mode the window disables
everything that could change the run (pushes, drive keys, controller,
teleop, state source, noise, reset) and shows the step count. At the end it
reports whether the replay matched the recording.

## What is recorded

| File | Contents |
|---|---|
| `meta.json` | format and version, creation time, git commit (with `+dirty` for local changes), SHA-256 of the robot model files, operator source, timestep, length in steps, the full config |
| `frames.npz` | every raw operator pose the perception pipeline received: source timestamp, landmarks (image, world, confidence), detection flag, and the temporal filter it went through |
| `events.jsonl` | one line per call that changed the session, with its step: mode, teleop on/off, state source, sensor noise scale, drive command, push, reset; and `pose`, which records the source timestamp of each operator pose the session took |
| `telemetry.npz` | robot state at 50 Hz: MuJoCo `qpos`, `qvel`, commanded torques, the estimated base pose |

No images are stored: a recording of a webcam session holds landmarks, not
video. About 3 MB per minute; arrays are float64 so the inputs replay exactly.

## How replay reproduces a session

The simulation is deterministic: the same inputs at the same steps give the
same result, sensor noise included (it is seeded and reseeded at every
reset). What varies between runs is when inputs arrive, so the recording
pins every input to a step:

- Steps are counted from the start of the recording, across resets.
- A recorded call (a push, a mode change, ...) is made again at its step,
  through the same session method.
- Operator poses are the subtle part. Live, the perception thread processes
  every camera frame, but the session only takes whichever result is newest
  when it looks, which depends on thread timing. The replay therefore runs
  the recorded raw frames through a fresh pipeline (filter, skeleton, intent
  are pure functions of the frame sequence) and hands the session the result
  for exactly the frame it took at that step.
- A recording starts from a reset, with perception restarted, because only
  that state can be rebuilt. Controller, estimator and filter history cannot.
  The restart is applied on the perception thread, and no pose from before it
  is handed out afterwards.

Two fixes in the session made this hold. Operator input is now polled on
control-period boundaries of the global step count, not wherever an
`advance` call began (the UI advances in uneven chunks). And a reset now
resets every cached controller, so switching to a mode used before the
recording starts from the same state as in the replay.

`replay --headless` compares the replay's telemetry with the recording's and
reports the first step where anything differs.

## Verification

| Test | Shows |
|---|---|
| `test_replay_reproduces_a_session_exactly` | a scripted session with every kind of call and an operator replays bit-exactly (370 telemetry samples over 7.4 s) |
| `test_a_live_session_replays_exactly` | the same with threaded perception, wall-clock ticks and a filter switch mid-recording |
| `test_replay_needs_neither_camera_nor_pose_model` | replay never opens a pose source or MediaPipe |
| `test_a_changed_recording_is_caught` | an edited push force replays but is reported as diverging after the push; the CLI exits 1 |
| `test_a_different_robot_model_is_refused` | a model hash mismatch is refused unless allowed |
| `tests/unit/test_recording_format.py` | exact round trip; malformed events, wrong version, missing files, bad arrays and pickled data are rejected |

Requirements and their traceability are in
[requirements/recording.md](requirements/recording.md); the format decision is
[ADR 0001](adr/0001-recording-format.md).

## Limitations

- Bit-exact replay is verified on the machine and commit that recorded. Across
  machines, operating systems or MuJoCo builds, floating-point results may
  differ; the commit and model hash are recorded so a mismatch can be
  explained, but this has not been tested.
- A replay needs the same code. After a behavior change the old recording
  replays, but `--headless` reports where it diverges.
- Recording starts with a reset; a session cannot be captured from the middle.
- The operator video isn't stored, so a replay shows the skeleton on a blank
  canvas.
- Telemetry is sampled at 50 Hz, so a divergence is located to within 10
  steps.
