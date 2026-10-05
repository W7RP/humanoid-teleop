# Requirements: recording and replay (Milestone 9)

| ID | Requirement | Verified by |
|---|---|---|
| REQ-REC-001 | A recording shall contain every raw operator pose the perception pipeline received after the recording started, with its source timestamp and the temporal filter it went through, and no camera images. | `test_round_trip_is_exact`, `test_a_live_session_replays_exactly` |
| REQ-REC-002 | A recording shall contain every session call that changes the simulation (mode, teleop on/off, state source, sensor noise scale, drive command, push, reset) with the physics step at which it took effect. | `test_replay_reproduces_a_session_exactly` (asserts every event kind occurs) |
| REQ-REC-003 | A recording shall contain, for each operator pose the session took, the step at which it took it. | `test_a_live_session_replays_exactly` |
| REQ-REC-004 | Replaying a recording with the commit, config and robot model it was made with shall reproduce the recorded joint positions, velocities and torques bit-exactly at every telemetry sample. | `test_replay_reproduces_a_session_exactly`, `test_a_live_session_replays_exactly` |
| REQ-REC-005 | Replay shall need neither a camera, a video file nor the pose model. | `test_replay_needs_neither_camera_nor_pose_model` |
| REQ-REC-006 | Loading shall reject a recording with a missing file, unknown format or version, malformed or out-of-order events, wrongly shaped or non-finite frame timestamps, or arrays that need pickle, with an error naming the problem. | `test_malformed_events_are_rejected`, `test_wrong_version_and_missing_files_are_rejected`, `test_bad_frame_arrays_are_rejected` |
| REQ-REC-007 | Replay shall refuse a recording made with different robot model files unless explicitly allowed. | `test_a_different_robot_model_is_refused` |
| REQ-REC-008 | A headless replay shall report whether it matched the recording and the first diverging step, and exit with status 0 only if it matched. | `test_a_changed_recording_is_caught`, `test_compare_finds_the_first_divergence` |
| REQ-REC-009 | A recording shall store the full configuration, and replay shall use it. | `test_config_survives_a_round_trip_through_plain_data`, replay tests |
| REQ-REC-010 | Recordings shall take less than 60 kB per second of session. | `test_recordings_are_small` |
| REQ-REC-011 | While replaying, the window shall not accept inputs that would change the run. | `test_replay_window_locks_the_controls` |
| REQ-REC-012 | The sandbox shall start and stop recordings from the window and save them under `recording.directory`. | `test_record_button_records_and_saves` |

Milestones 1 to 8 predate numbered requirements; their behavior is pinned by
the test suite and described in the other documents.
