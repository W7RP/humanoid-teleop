# Sensors and state estimation

Up to Milestone 7, every controller read the simulator's own state: exact
positions, velocities and contacts. A real robot has none of that. It has
joint encoders, an IMU and whatever it can infer about its feet. Milestone 8
gives the robot those sensors, with noise, and rebuilds its state from them.
The controllers run on that estimate by default. They didn't change: the
estimator produces the same `RobotState` the simulator did.

![Walking in place on the estimate: the Estimation tab compares it with ground truth](images/estimation_tab.png)

```text
MuJoCo ──► SensorSuite ──► SensorReadings ──► StateEstimator ──► RobotState ──► controllers
  │        encoders, IMU,                      contacts, EKF,         ▲
  │        foot forces + noise                 kinematics             │ estimated (default)
  └────────────────────────────── sim.state() ────────────────────────┘ or ground_truth
```

| Module | Role |
|---|---|
| `simulation/sensors.py` | `SensorSuite`: what the robot can measure, with seeded noise |
| `estimation/ekf.py` | `LeggedEkf`: error-state EKF over the IMU's position, velocity, orientation and gyro bias |
| `estimation/state_estimator.py` | `StateEstimator`: contact detection, the EKF, and the full `RobotState` from it |
| `estimation/rotations.py` | Quaternion and cross-product helpers |
| `app/state_provider.py` | Reads the sensors, updates the estimator every control step, hands the controllers the chosen source |
| `experiments/estimation_accuracy.py` | Estimate against truth, closed loop, at three noise levels |

The estimator runs every control step whichever source the controllers get,
so its error is always visible. **Controllers see** (or
`estimation.state_source`) switches the source live, and **Sensor noise**
scales every noise term (0×, 1×, 3×, 10×).

## Sensors

| Sensor | Reads | Noise (1×) |
|---|---|---|
| Joint encoders (29) | position, velocity | 14-bit quantization (0.38 mrad), 0.2 mrad and 0.02 rad/s white noise |
| IMU gyro (the G1's pelvis IMU) | angular velocity, body frame | 0.004 rad/s per sample, plus a bias drawn at each reset (σ 0.005 rad/s) |
| IMU accelerometer | specific force, body frame (+g up at rest) | 0.03 m/s² per sample, bias σ 0.05 m/s² |
| Foot force (2) | normal force per foot | 5 N |
| Motor current | applied joint torque | none |

The gyro and accelerometer are the model's own `imu_in_pelvis` sensors. Their
`noise` attributes are ignored by MuJoCo, so the noise is added here. All
noise comes from one generator seeded in the config, so a run is repeatable
(Milestone 9 replays it). A reset redraws the biases, like switching the
robot on again.

The real G1 has no foot force sensors; robots usually infer contact from
motor currents. A force sensor stands in for that inference, and it is noisier
than it looks: at 3× noise, contact flags flicker.

## The estimator

**Contact.** Each foot's force with hysteresis: in contact above 20 N, out
below 10 N.

**Kinematics.** The measured joint angles give each foot's position and
velocity relative to the IMU, in the body frame. One evaluation per step
gives the feet, the COM and its velocity relative to the base.

**EKF.** An error-state extended Kalman filter tracks the IMU's position p,
velocity v, orientation R and gyro bias b:

```text
predict   a = R f - g      p += v dt + a dt²/2      v += a dt      R ← R Exp((ω - b) dt)
correct   each stance foot stays where it touched down:   anchor = p + R r
          ... and doesn't move:                             0 = v + R ((ω - b) × r + ṙ)
          standing still on both feet, the gyro's yaw axis reads its bias
```

A foot is trusted in proportion to its share of the load, since a foot that
is touching down or lifting off carries little and still moves. Anchors sit
on a flat floor at z = 0, which keeps height from drifting. The details,
including the Jacobians, are in `estimation/ekf.py`.

**Why an EKF.** The legs make tilt observable. A tilt error swings a stance
foot 0.7 m below to the wrong place, and the filter sees it at once. A
gravity-following filter can't do that: while the robot walks, its own
acceleration looks like tilt to an accelerometer.

**What can't be observed.** Heading and horizontal position have no absolute
reference. The estimate's world frame is where the robot started: level, at
its starting position, heading zero. In the simulation that coincides with
the true frame at reset, which is why errors against the truth make sense.
After that, heading and position drift by as much as the feet slip.

## Accuracy

`python -m humanoid_teleop.experiments.estimation_accuracy` (about 30 s on
32 cores). Each case stands for 2 s, then walks or takes a push, for 22 s in
all. The controllers run on the estimate. At 1× noise:

| Case | Tilt RMS | Heading max | Drift | COM velocity RMS | Contacts agree | Survived |
|---|---|---|---|---|---|---|
| standing | 0.12° | 0.27° | 1 mm | 4 mm/s | 100 % | yes |
| push 40 N forward | 0.12° | 0.28° | 1 mm | 4 mm/s | 100 % | yes |
| forward 0.15 m/s | 0.12° | 0.83° | 76 mm | 14 mm/s | 98 % | yes |
| forward 0.25 m/s | 0.17° | 1.32° | 85 mm | 26 mm/s | 100 % | yes |
| backward 0.15 m/s | 0.20° | 0.89° | 15 mm | 42 mm/s | 100 % | yes |
| sideways 0.1 m/s | 0.14° | 1.48° | 17 mm | 12 mm/s | 100 % | yes |
| turn 0.2 rad/s | 0.19° | 2.17° | 81 mm | 16 mm/s | 100 % | yes |
| walk 0.1 + turn 0.2 | 0.21° | 0.62° | 82 mm | 68 mm/s | 100 % | fell at 9.1 s |

Drift is the final horizontal error after about 2–3 m of walking. The same
cases on ground truth all survive.

**Noise.** With perfect sensors (0×) the results barely change: the errors
are the estimator's model, not the noise. At 3×, standing and pushes still
hold (0.37° tilt), but every walking case falls within 6–9 s. Contact flags
then agree only 85–88 % of the time.

**Closed loop on the hard cases.** On 22 hard cases picked from the
Milestone 6 tuning (turns with arm swing, running, phase-shifted starts, the
full scenario), the estimate survives 20 and ground truth 22. These were run
ad hoc and are not scripted in this repository; the walking envelope below
is the reproducible check. Both failures involve walking while
turning. On the walking envelope experiment, the estimate survives 18 of 19
cases for 60 s; the one fall is walking backward at 53 s.

**One seed is luck.** All of the above uses sensor-noise seed 0. Repeating
the envelope over seeds 0–7
(`walking_envelope --duration 60 --state-source estimated --seeds 8`, about
7 min with 16 workers) shows seed 0 was the best of the eight:

| Cases | Survived 60 s, of 8 seeds |
|---|---|
| straight forward, sideways, diagonal, slow turn (0.15 rad/s), operator walk | 8 each |
| backward 0.15 m/s, operator strafe | 7 each |
| turn in place 0.3 rad/s (left / right) | 6 / 5 |
| forward 0.1 m/s while turning 0.2 / -0.3 rad/s | 5 / 3 |
| clamped command, operator run, operator turn | 4 each |
| operator: full scenario | 3 |
| all | 120 of 152 |

The full scenario on ground truth survives 32 of 32 seeds even with 0.5 mm
of operator landmark noise added, so the falls come from the estimate:
turning is where its heading and velocity errors matter most. On the
estimate with seed 0, the scenario's integration test passed on one CPU and
fell on another, since a different rounding acts like a different seed; the
test now runs on the true state and checks intent driving locomotion.

## What tuning found

| Symptom | Cause | Fix |
|---|---|---|
| A 17° tilt error at start, and 0.2 m of position error while standing | the first accelerometer reading came as the robot settled onto its feet (0.5 g) | start level unless the reading is close to 1 g |
| The first filter (gravity-following tilt, a Kalman filter for velocity) walked only straight on its estimate | walking accelerations read as tilt: 3–5° of pitch error, and the robot leaned into it; given the true orientation, 3 of 4 failing cases walked | the EKF, which sees tilt through the legs |
| 1–2 cm/s of velocity error through every single support | the IMU sits 9 cm from the pelvis origin; mixing its acceleration with leg odometry of the origin is off by ω × lever arm | filter the IMU's own point |
| Velocity spikes of 4 cm/s at touchdown and lift-off | a lightly loaded foot was trusted as if planted | trust in proportion to load |
| Heading drifted 0.43°/s while walking | the yaw-rate bias settled with the wrong sign: walking barely observes it, and foot slip was blamed on it | learn it standing still (zero-rate update) |
| ... then the robot tipped over standing | applied to all three axes, the update learned a slow tip as pitch bias, which let it tip further | yaw axis only |
| The robot fell when an operator ran in place | the pelvis's sway under the arm pump was learned as gyro bias (0.02 rad/s in half a second) | a tighter bias prior (0.001 rad/s): 20 of 22 hard cases, against 17 at 0.003 and 0.01 |
| Turning fell on the estimate | contact at 40 N registered touchdown late | 20/10 N hysteresis |
| A 5 ms force filter rescued 3× noise (5 of 8 walking cases instead of 2) | | but its latency cost 3 of 22 hard cases at 1×: left off (`contact_filter_time`) |

Ablation did most of the diagnosis: ground truth with one estimated piece
swapped in at a time (orientation, velocity, contacts, feet) showed which
piece broke walking.

## Cost

The estimator adds about 0.4 ms per control step. Headless walking dropped
from 2.4× to 1.8× real time, and standing from 2.8× to 1.8×. Sensing used to
read the simulator's state twice per step, and `np.cross` had a lot of
overhead; fixing both won back 10 %.

## Limitations

- **Turning is the weak axis.** Walking while turning falls on the estimate
  in starts where ground truth holds. The estimate's errors stay small there
  (under 0.3° and 3 cm/s until the robot tips), so the margin is in the
  walking controller as much as in the estimator.
- **Flat ground.** Foot anchors assume a floor at z = 0. Stepping onto a prop
  or a slope would corrupt the height.
- **Heading and position drift.** They are anchored only by feet that don't
  slip; the G1's narrow feet slip in yaw while turning.
- **No accelerometer bias estimate.** It is small (0.05 m/s², about 0.3° of
  tilt), and the legs absorb most of it.
- **3× noise is too much for walking.** Contacts flicker and every walking
  case falls; filtering helps at a latency cost.
- **No latency or dropouts yet.** Sensors are read instantly and never fail.
  Milestone 10 adds both.
- **Force sensors the real robot lacks.** Real contact estimation from motor
  currents is noisier and slower.
