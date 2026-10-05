# ADR 0001: Recording format and replay strategy

Status: accepted (Milestone 9, 2026-10-05)

## Context

Sessions must be recorded and replayed without the camera (the project's
definition of done, items 13 and 14), and replays should serve as regression
data for perception, estimation and control. The simulation is deterministic
given its inputs, but a live session's inputs arrive by wall-clock timing: the
perception thread runs on its own, and the UI advances physics in uneven
chunks. Webcam video must not end up in the repository.

## Decision

- Record from a reset, never mid-session.
- Record inputs, not outputs: the raw pose landmarks the perception pipeline
  received, and each session call with the physics step it took effect at,
  including which pose the session took at which step.
- Replay by rerunning perception on the raw frames and repeating each call at
  its step. Verify with 50 Hz telemetry of the robot state.
- Store a directory of `meta.json`, `events.jsonl` and two `npz` files
  (float64, loaded with `allow_pickle=False`), versioned, validated on load.

## Alternatives considered

- Record perception results (filtered pose, skeleton, intent) instead of raw
  frames. Simpler, but a replay could no longer test changes to filtering or
  intent recognition.
- Snapshot the full state at any time. MuJoCo state is easy to save; the
  controllers', estimator's and filters' internal state is not, and keeping
  every class serializable would cost more than starting from a reset.
- Record video. Large, privacy-sensitive, and only needed to re-run pose
  estimation, which isn't deterministic across MediaPipe builds anyway.
- Pickle. One line of code, but loading a recording would execute code from
  a file; recordings are data from outside.
- rosbag2 or MCAP. Standard in robotics, but this project has no ROS
  dependency, and four small files are easy to inspect and diff.

## Consequences

- Replays are bit-exact on the recording machine and commit, live sessions
  included. Across machines this is not guaranteed; the commit and model hash
  are recorded so a divergence can be traced.
- Any behavior change makes old recordings diverge; the replay reports where.
- The session API must route every input that affects the simulation through
  a recorded method. A new input that bypasses it would break replay, and
  only the replay tests would notice.
