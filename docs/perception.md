# Perception

Milestone 3 builds the human side of the system: from images of a person to a
normalized skeleton with joint angles. It is deliberately not connected to the
robot yet; Milestones 4–6 will read its output.

```text
VideoSource ──► PoseEstimator ──► PoseFilter ──► build_skeleton ──► HumanSkeleton
 webcam:N        MediaPipe         none            body frame,       angles, limbs,
 file / dir      (Tasks API)       exponential     scale, angles     velocities,
 stream URL                        one_euro                          torso mode
        │
SyntheticPoseSource ─────────────┘   (poses with known angles, no camera or model)
```

| Package | Contents |
|---|---|
| `perception/` | `video_source.py`, `pose_estimator.py` (the only file that imports MediaPipe), `pose_types.py`, `synthetic.py`, `temporal_filter.py`, `pose_source.py` |
| `motion/` | `human_skeleton.py` (types), `normalization.py` (PoseFrame to HumanSkeleton) |
| `app/` | `perception_pipeline.py` (wiring), `perception_runner.py` (background thread) |

Nothing in `perception/` or `motion/` knows about the robot.

## Sources

`python -m humanoid_teleop pose --source <spec>`:

| Spec | Source |
|---|---|
| `webcam:0` | camera index through OpenCV (live) |
| `http://…`, `rtsp://…` | network stream (live) |
| `path/video.mp4` | video file. Timestamps come from the frame index and frame rate, so a recording keeps its own timing however fast it is processed |
| `path/dir/` | image sequence in name order, at `perception.image_sequence_fps` |
| `synthetic:<motion>` | generated poses: `idle`, `wave`, `arms`, `walk`, `look`, `lean`, `squat` or `demo` (cycles through all of them) |

Every frame carries two clocks. `timestamp` is source time, used by the
filters and for velocities. `capture_time` is wall time at capture, used to
measure latency.

## Pose estimation

The estimator is MediaPipe Pose Landmarker "full", version 1, in VIDEO mode
(it tracks between frames). The model is downloaded once and checked against a
pinned SHA-256 (`python -m humanoid_teleop fetch-models`). The `latest` URL
serves a different file than `/1/`, so pinning matters for reproducibility. On
the test clips both versions give identical angles.

The estimator returns a `PoseFrame` with 23 named landmarks, a subset of
MediaPipe's 33 (the eye corners and mouth are dropped), each with:

- normalized image coordinates;
- metric "world" coordinates: hip-centred, camera-aligned (x right, y down,
  z away from the camera), in metres;
- a confidence: min(visibility, presence).

Left and right are the person's own sides. On this machine (CPU only),
estimation takes about 10 ms per frame for 480p video.

## The skeleton

### Body frame

Positions are expressed in a frame attached to the torso, not the camera:

```text
up      = normalize(shoulder_mid - hip_mid)
left    = normalize(across - (across·up) up),   across = (L_hip − R_hip) + (L_sh − R_sh)
forward = left × up
```

So the skeleton's positions don't change when the person turns or walks
around; a test checks this exactly. Turning and moving appear in separate,
camera-relative fields:

- `body_yaw`;
- `root_image`: the hip midpoint in image coordinates (for strafing later);
- `torso_image_length`: torso length in normalized image units, as a distance
  proxy.

`shoulder_width` and `torso_length` are the person's own proportions in metres.
Retargeting will need them, because the operator and the G1 are not the same
size.

### Upper-body mode

The first real clip, a signer at a desk distance, had the hips out of frame,
and the original frame needed them, so no skeleton came out at all. That is the
normal teleoperation set-up, so when the hips are below the confidence
threshold the frame is built from the shoulder line and the camera's vertical:

```text
left    = normalize(L_sh − R_sh)
up      = normalize(cam_up − (cam_up·left) left)
hip_mid ≈ shoulder_mid − 1.3 · shoulder_width · up      (estimated)
```

In this mode `torso_mode` is `upper`, torso pitch is NaN (it can't be
observed), and torso roll is the tilt of the shoulder line.

### Angles

All angles are in radians. NaN means "not observable": a landmark the angle
needs is below `perception.landmark_confidence_threshold`.

| Angle | Definition |
|---|---|
| elbow, knee flexion | angle between the two limb segments (0 = straight) |
| shoulder elevation | angle between the upper arm and hanging straight down (0 down, 90° level, 180° overhead) |
| shoulder plane | direction of the raise: 0° forward, 90° out to the side, 180° backward. NaN below 15° elevation, where it is ill-conditioned |
| hip flexion / abduction | thigh direction, forward and outward components |
| head yaw / pitch | ear-midpoint → nose direction relative to the torso |
| torso pitch / roll | torso axis from vertical, assuming an upright camera |
| body yaw | heading relative to facing the camera |

Shoulders use elevation and plane instead of flexion and abduction because
the synthetic "wave" exposed a flaw. An arm raised 150° sideways decomposed
into "flexion 180°, abduction 150°", which is meaningless; elevation and plane
read 150° and 90°.

Every angle is checked against the synthetic figure's exact inputs (to 1e-6°)
in `tests/unit/test_skeleton.py`.

## Temporal filtering

Filters implement one interface (`PoseFilter`) and are chosen with
`filter.kind` or live in the pose window:

- **none**: pass-through.
- **exponential**: α = 1 − exp(−Δt/τ), so smoothing is independent of frame rate.
- **one_euro**: the One Euro filter (Casiez, Roussel & Vogel, CHI 2012).
  Low-pass with cutoff f_c = f_min + β·|ẋ|: heavy smoothing when still, little
  lag when moving.

All three share two behaviours:

- A landmark below the confidence threshold keeps its last good value instead
  of following a guessed position.
- A whole-pose dropout is bridged for `hold_time` (0.25 s) with the last pose,
  marked `stale`. After that the filter resets and reports nothing.

### Choosing the default

How noisy is MediaPipe? On the standing frames of the squat clip, metric
landmarks jitter about 1 mm (0.4 mm at the shoulder, 2.4 mm at the wrist).
VIDEO mode already smooths internally. A real webcam in ordinary light will be
noisier, and Milestone 10 will inject 30 mm on purpose. So the filters were
compared on synthetic motion with 1, 10 and 30 mm of added noise (results in
[experiments.md](experiments.md#filter-trade-off-milestone-3)).

The commonly quoted One Euro setting (f_min 1 Hz, β 0.5) was the worst option
for limbs: 80–90 ms of lag, and more error than no filter at 1 and 10 mm. The
default is now f_min = 1 Hz, β = 20 (β is per m/s here):

- **10 mm noise:** jitter falls 2–3×, at no more than 20 ms of lag.
- **30 mm noise:** jitter halves with no measurable lag.
- **~1 mm (clean MediaPipe):** it adds error, 4 mm on the wave and 11 mm on
  the walk's fast knee lifts, because there is little noise left to remove.
  Choose `none` for clean, well-lit footage.

## Running

| Command | |
|---|---|
| `python -m humanoid_teleop fetch-models` | download and verify the pose model |
| `python -m humanoid_teleop pose` | window with the default source (`synthetic:wave`) |
| `python -m humanoid_teleop pose --source tests/fixtures/media/signer_upper_body.mp4` | recorded video |
| `python -m humanoid_teleop pose --source webcam:0` | live camera |
| `python -m humanoid_teleop pose --headless --source … --max-frames 300` | no window; logs angles and throughput |

The pose window shows the video with the filtered skeleton (person's left in
blue, right in orange, low-confidence joints as red rings) and, optionally,
the raw estimate in grey. Alongside it are the body-frame skeleton from the
front and side, the joint angles, and pipeline statistics (frame rate,
processing time, latency, detection rate, confidence, torso mode, dropout
hold). The filter can be switched live.

### Webcams under WSL2

WSL2 exposes no cameras by default (there is no `/dev/video*`). This WSL kernel
has the UVC driver and USB/IP built in, so a USB webcam can be attached with
[usbipd-win](https://learn.microsoft.com/windows/wsl/connect-usb):

```powershell
# Windows, administrator PowerShell, once:
winget install usbipd
usbipd list                       # find the camera's BUSID
usbipd bind --busid <BUSID>
# each session:
usbipd attach --wsl --busid <BUSID>
```

Then, in WSL, `ls /dev/video*` should list the camera, and
`python -m humanoid_teleop pose --source webcam:0` uses it (your user needs to
be in the `video` group). A built-in laptop camera that isn't on USB can't be
forwarded this way.

This works but is slow. A Microsoft LifeCam VX-5000 gave 1–3 fps through
usbipd at any resolution and exposure, against 16 fps on Windows: usbipd
forwards a webcam's isochronous transfers poorly. The faster route is to
capture on Windows and stream to WSL:

```bash
py.exe -m pip install --user opencv-python   # once, Windows Python
scripts/webcam-bridge.sh                     # prints the stream URL
uv run python -m humanoid_teleop sandbox --teleop http://172.31.176.1:8090/stream
```

`tools/webcam_bridge.py` captures with Media Foundation (DirectShow gave
4 fps) and serves MJPEG only on the Windows side of the WSL network. Through
it the same camera reached 13 fps in WSL and the pose pipeline ran at
12.7 fps. Two Windows settings get in the way: an app holding the camera
(Discord did), and "Let desktop apps access your camera" being off.

Live sources are read on their own thread and only the newest frame is kept,
so a pipeline slower than the camera works on the latest picture instead of
falling further behind.

## Limitations

- **One person.** The estimator tracks the most prominent pose.
- **Monocular depth.** MediaPipe's metric coordinates are a learned estimate.
  Depth (toward or away from the camera) is the least reliable axis, so
  forward/backward arm motion is less trustworthy than sideways motion.
- **Upright camera assumed.** Torso lean and body yaw take the camera's
  vertical as gravity. A tilted camera shows up as a constant lean offset.
- **Back views confuse left and right.** In the squat clip (filmed from
  behind) body yaw reads about 135°. Teleoperation assumes the operator faces
  the camera.
- **No calibration yet.** Head pitch is relative to the ear→nose line, which
  is not level for most people; the intent layer will need a neutral-pose
  calibration.
- **Live latency unmeasured.** The live path has run against a real camera
  (above), but the end-to-end delay from the operator's motion to the robot's
  hasn't been measured.
