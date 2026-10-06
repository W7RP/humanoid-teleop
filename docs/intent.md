# Intent recognition

Milestone 4 copies what the operator's arms do. Milestone 5 adds what the
operator *means*. Stepping in place is a request to walk, not a leg motion to
copy, and turning the shoulders is a request to steer. The intent layer turns
the skeleton stream into explicit, named states and into the commands the
robot's legs will follow.

```text
HumanSkeleton ──► feature low-pass ──► debounced rules ──► active intents ──► primary (display)
      │                                      │
      └─► gait detector (steps, cadence) ────┤
                                             ├──► LocomotionCommand (fwd, lateral, yaw rate, gait)
                                             └──► crouch depth ──► robot stance
```

| Module | Role |
|---|---|
| `motion/triggers.py` | `DwellTrigger`, `HysteresisTrigger`, `LowPass`: the building blocks |
| `motion/gait.py` | Walking-in-place detection: steps, cadence, phase, mode, speed |
| `motion/intent.py` | `IntentRecognizer`: the rules, the locomotion command, crouch depth |
| `perception/scenario.py` | A scripted operator with ground-truth labels |
| `experiments/intent_accuracy.py` | Recall, false positives, latency and flicker per intent |

The recognizer runs inside the perception pipeline, so the pose window and the
sandbox show the same intents. It is deterministic and rule-based on purpose:
every decision can be traced to a threshold in `config/default.yaml`, and
nothing needs training data.

## Rules

Every intent is a debounced condition. It turns on once its measured value
passes `enter` for `on_time`, and off once it falls below `exit` for
`off_time`. The gap between enter and exit is what stops flicker at the
threshold.

| Intent | Rule | Robot effect |
|---|---|---|
| LOOK | head turned relative to the torso: \|head yaw\| > 20° (exit 12°) | waist yaw (since M4; the G1 has no neck) |
| POINT | an arm straight (elbow < 25°), raised above 50° and held still (< 0.3 m/s over 0.3 s) | a pink ray continues the robot's arm in the 3D view |
| REACH | a hand ahead of its shoulder by 45 % of arm length, raised 35–120°, elbow < 70°, not POINT | label and direction |
| CROUCH | both knees bent: the smaller knee flexion > 35° (exit 25°) | the robot lowers its stance, by up to 17 cm |
| WALK | gait detector: alternating steps, cadence < 2.6 steps/s | forward velocity command |
| RUN | gait detector: cadence ≥ 2.6 steps/s (exit 2.3) | faster forward velocity command |
| TURN | shoulders turned away from the camera: \|body yaw\| > 15° (exit 10°), up to 75° | yaw-rate command |
| STRAFE | stepped sideways out of the calibrated neutral spot by > 0.35 torso lengths | lateral velocity command |
| STOP | both wrists above the head (0.3 s) | zeroes every locomotion command at once |
| IDLE | none of the above | |

Intents can overlap: look while pointing, turn while walking. A fixed priority
picks one for display (STOP, RUN, WALK, TURN, STRAFE, CROUCH, POINT, REACH,
LOOK). Interactions that matter:

- STOP overrides all locomotion and suppresses the arm intents, since arms
  raised for STOP aren't a point.
- Crouching suppresses all locomotion: walking, turning and strafing. The
  walking controller can't crouch while it steps, and a crouching operator
  isn't asking to move.
- A body yaw beyond 75° means the operator is side-on or has their back to
  the camera, not that they are steering. A squat video filmed from behind
  read as a 140° turn and spun the robot in place until it fell; now the
  panel notes "facing away" and nothing turns.

**Turning versus looking.** Head yaw is measured relative to the torso, and
body yaw relative to the camera. Turning the whole upper body therefore
steers without triggering LOOK, while turning only the head looks around
without steering.

**Strafing needs a reference.** The neutral spot is learned from the first
second of standing still. The hip midpoint's horizontal image position is
divided by the torso's image length, so the offset is in torso lengths and
doesn't depend on distance to the camera. An operator who starts off to one
side calibrates there. The spot is forgotten if the operator is out of view
for 2 s.

## Walking in place

Signal: the difference of the two hip-flexion angles, left minus right
(low-passed at 80 ms). Stepping in place lifts the knees alternately, so the
signal swings positive and negative. A step is a crossing of ±20°, and steps
must alternate, so pumping one knee or shifting weight doesn't count.

| Output | Definition |
|---|---|
| mode | WALK after 2 alternating steps; RUN above 2.6 steps/s (exit 2.3); STAND after 0.9 s with no step |
| cadence | 1 / median of the last 4 step intervals |
| phase | time since the last step × cadence (0..1); swing leg = the one that last lifted |
| intensity | mean peak hip-flexion difference of recent steps |
| direction | backward while the torso leans back more than 10° |
| speed | cadence → the robot's m/s, piecewise linear: 1.0 → 0.05, 2.0 → 0.1, 2.6 → 0.2, 3.5 → 0.3 (clamped to the walking envelope, 0.25) |

The command is acceleration-limited (1 m/s², 2 rad/s²), so a detection edge
or a cadence update never becomes a velocity step for the legs.

Gait needs the legs in view. At a desk, the skeleton's upper-body mode has
no hips or knees, and the intent panel says "legs not visible: no gait".

## Robot side

![The operator crouches; the robot lowers its stance by 17 cm and stays balanced](images/intent_crouch.png)

- **CROUCH** moves the controller's stance between the standing posture
  (hip −0.2, knee 0.4, ankle −0.2 rad) and a crouched one (−0.7, 1.4, −0.7),
  in proportion to the operator's knee bend. The legs move at no more than
  1 rad/s. The balance controller keeps working throughout: the robot sinks
  from 0.777 to 0.613 m and stays STABLE. A bend of 0.9 rad fell over, because
  the ankle pitch limit (−0.87 rad) stops the foot staying flat, so 0.7 is the
  configured maximum.
- **WALK, RUN, TURN, STRAFE** produce a `LocomotionCommand`, which the
  walking controller executes (Milestone 6, [locomotion.md](locomotion.md)).
  Speeds are in the robot's range, not the operator's: a brisk human walk of
  2 steps/s walks the G1 at 0.1 m/s. In posture mode, or with locomotion
  disabled, the robot holds its stance and the UI says so; the rest of
  teleoperation works without locomotion.
- **POINT** draws a ray from the robot's hand along its own arm, in the
  third-person view.

## Accuracy

`python -m humanoid_teleop.experiments.intent_accuracy` runs a 58 s scripted
operator through the full perception path (filter, skeleton, intent):

- idle (calibration), then LOOK, POINT, REACH, CROUCH;
- WALK, RUN, WALK + TURN;
- TURN, STRAFE, STOP.

Segments blend over 0.5 s, so the scripted operator moves continuously.
Gaussian noise is added to the landmarks. "Settled" leaves out the first
1.5 s after each label change, which separates steady-state correctness from
latency.

| noise | exact intent set, all frames | exact, settled frames | missed segments | spurious activations |
|---|---|---|---|---|
| 0 mm | 74.7 % | **100 %** | 0 | 2 (REACH) |
| 10 mm | 74.7 % | **100 %** | 0 | 2 (REACH) |
| 20 mm | 74.2 % | **100 %** | 0 | 2 (REACH) |
| 30 mm | 70.5 % | 93.3 % | 1 (POINT) | 2 |

The all-frames figure is lower mostly because of latency. Onsets take
0.6–1.0 s from the start of a segment, and 0.5 s of that is the operator still
moving into the pose. RUN takes 1.4 s, because the cadence median has to fill
with fast steps. WALK and RUN take 1.0 s to clear, which is the 0.9 s step
timeout. The two spurious REACH activations are the arm passing through the
reach zone on its way up to the point and back down.

**At 30 mm, POINT fails.** A held hand appears to move at 0.25 m/s (median)
through the noise, so "held still" rarely holds for long enough, and it
reads as REACH instead. A stillness rule needs either cleaner landmarks or a
longer window. That trade-off belongs with the robustness experiments of
Milestone 10.

### What tuning found

| Symptom | Cause | Fix |
|---|---|---|
| REACH on every forward arm swing while walking | 25° of swing with bent elbows puts the hand in front of the shoulder | REACH needs 35° of elevation |
| REACH flashed while raising an arm to point | the arm passes through the reach zone | REACH dwell 0.4 s (was 0.2) |
| POINT reported for STOP | arms straight overhead and still | arm intents are suppressed while the hands are up |
| A held point read as moving at 10 mm noise | speed from frame-to-frame differences of noisy positions: 0.29 m/s | speed from displacement over 0.3 s |
| LOOK stuck on, phantom steps at 30 mm | decisions acted on the lightly filtered landmarks meant for retargeting | 150 ms low-pass on decision features; gait band 12° → 20° |
| "calibrating" stayed on screen after calibrating | a row that came and went left stale text | intent rows have a fixed layout (tested) |

## Limitations

- **Synthetic validation only.** The rules are checked on a scripted
  operator and on two real clips (a seated signer: no false locomotion; a
  squat: CROUCH). A live operator will move less cleanly, and the thresholds
  will need a real session to tune.
- **Latency of about 1 s for gait** follows from needing two alternating
  steps, and is the price of not reacting to a single knee lift.
- **Backward walking** relies on leaning back while stepping. That works as a
  convention, but nobody does it naturally.
- **The strafe neutral spot** assumes the camera faces the operator. A
  camera at an angle turns forward steps into sideways offsets.
- **No calibration of personal ranges** (how high someone lifts their knees,
  how far they turn).
