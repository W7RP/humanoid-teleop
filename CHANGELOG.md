# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/). No release has been
tagged yet; milestones 1 to 8 predate this file (see the README's status table
and the git history).

## [Unreleased]

### Added
- Session recording and replay (Milestone 9): `--record` for `sandbox` and
  `headless`, a Record button, and a `replay` command that plays a recording
  in the window or checks it headless against the recorded telemetry.
- Recording format version 1 (ADR 0001) with validation on load.
- `PerceptionPipeline.restart` and a frame sink for recording raw poses.

- `tools/webcam_bridge.py` and `scripts/webcam-bridge.sh`: stream a Windows
  webcam to WSL (13 fps where usbipd gave 1-3).
- `render` command: a teleoperated run saved as video, robot view with the
  operator inset; the README's demo clip.
- README: the demo clip and a results summary.
- GitHub Actions CI running `scripts/check.sh`, with software OpenGL so the
  rendering tests run.
- `walking_envelope --seeds N`: survival per case over sensor-noise seeds.

### Fixed
- An operator facing away from the camera (|body yaw| > 75°) no longer reads
  as a turn command; a squat video filmed from behind spun the robot.
- Crouching suppresses turning and strafing as well as walking.
- Live video sources keep only the newest frame instead of queueing, so a slow
  pipeline no longer falls further and further behind the camera.
- Dropdowns under WSLg: the app prefers Qt's X11 backend under WSL.

### Changed
- Operator input is polled on control-period boundaries of a session-wide
  step count, so the result no longer depends on how `advance` is chunked.
- A session reset now resets every cached controller, not only the active one.
- `TeleopInput.poll` takes the step as well as the simulation time.
- Docs say that the 22- and 26-case hard walking batteries were run ad hoc and
  are not in the repository; the walking envelope is the reproducible check.
- README: the live webcam path has run against a real camera.
- README and estimation docs: walking on the estimate survives 120 of 152
  one-minute runs over 8 seeds, not the 18 of 19 that seed 0 alone gives.

### Known issues
- `test_walking_in_place_walks_the_robot_and_stopping_stands_it` runs on the
  estimate with seed 0 and falls at about 43 s on GitHub's runners, while
  passing locally: the full scenario survives only 3 of 8 seeds on the estimate.
