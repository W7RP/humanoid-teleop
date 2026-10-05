# Robot model

## Choice: Unitree G1 from MuJoCo Menagerie

The simulated robot is the 29-DOF Unitree G1 (`g1.xml`) from
[MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie),
BSD-3-Clause, vendored under `models/unitree_g1/` (see `PROVENANCE.md` there).

Alternatives considered:

| Model | Why not |
|---|---|
| MuJoCo's `humanoid.xml` | A capsule figure built for RL benchmarks: no real masses, gear-scaled torques, no wrist or ankle-roll joints. |
| Unitree H1 (Menagerie) | 1.8 m and 50 kg, with no wrists and a single ankle DOF per leg. Less suitable for arm retargeting and ankle balance. |
| A custom simplified humanoid | Would need inertias and limits invented by hand. A real robot's published numbers make the physics a better test of the controllers. |

The G1 has every joint the project brief calls for (shoulders, elbows, wrists,
hips, knees, ankles, plus a 3-DOF waist), manufacturer-derived inertias, joint
ranges and torque limits. It is also small (1.32 m, 33 kg), which makes balance
forgiving enough for a classical controller to be realistic. Menagerie's MJX
variant of the same robot has been transferred to hardware, so its tuning is a
useful reference.

## Numbers

| | |
|---|---|
| Total mass | 33.34 kg |
| Standing pelvis height (`stand` keyframe) | 0.79 m |
| Actuated joints | 29: 6 per leg, 3 waist, 7 per arm |
| Torque limits | hips 88 / 139 N m, knees 139, ankles 50, waist 88 / 50, shoulders and elbows 25, wrist roll 25, wrist pitch/yaw 5 |
| Foot contact | four 5 mm spheres per foot at the sole corners (heel x = -0.05 m, toe x = +0.12 m) |
| Other collision geometry | convex hulls of the link meshes, cylinders at the shoulders |

`python -m humanoid_teleop info` prints every joint with its range and torque limit.

The feet are named in the config (`robot.left_foot`, `robot.right_foot`): the
bodies whose sphere geoms touch the ground, and their ankle joints. The
simulation reports contact points, contact state and normal force for each
foot, and the balance controller drives those ankle joints.

## Changes applied at load time

The vendored XML is never edited. `simulation/robot.py` and
`simulation/environment.py` modify the model through MuJoCo's `MjSpec` API
when it is loaded:

1. **Torque actuation.** Menagerie's G1 uses MuJoCo `position` actuators,
   which run a PD loop inside the physics engine. They are replaced with
   `motor` actuators (torque = control input, gain 1), with the control range
   set to the joint's `actuatorfrcrange`. Control therefore lives entirely in
   this project's controller layer, and torque saturation is explicit.
2. **Keyframe controls zeroed.** The `stand` keyframe stored position targets
   for the old actuators; as torques they would be meaningless.
3. **Stiffer joint limits.** MuJoCo's default limit constraint (time constant
   0.02 s) let a free forearm driven at full torque overshoot its limit by
   0.28 rad. The project uses 0.008 s (`simulation.joint_limit_time_constant`),
   the value in Menagerie's MJX G1, which cuts that to 0.08 rad. 0.004 s
   (2 × timestep, MuJoCo's stability floor) brought overshoot under 0.02 rad,
   but made the resting robot creep and chatter on the floor.
4. **World.** A flat floor plane, skybox, lighting, and the configured
   timestep and gravity. The floor outranks the robot's geoms in contact
   priority, so `scene.floor_friction` governs the feet (the model's own foot
   friction, 0.6, used to win). Static props (`scene.props`) give the head
   camera something to see. The offscreen framebuffer is sized to the largest
   configured view.
5. **Head camera.** A camera named `head_camera` on `torso_link`, at the
   face (8.5 cm ahead of the torso origin, 40 cm up), pitched 25° down with a
   60° vertical field of view. The real G1 has a depth camera there. See
   [views.md](views.md).

## Limitations

These are deliberate simplifications or properties of the upstream model, and
they bound how realistic the results can be:

- **A simple motor model.** Torque is limited by a linear torque-speed curve
  built from Unitree's URDF speed limits (see [control.md](control.md#motor-model)).
  The knee of that curve is assumed, and there are no current dynamics, gearbox
  friction or thermal limits.
- **Ankle torque limit uncertain.** Menagerie's MJCF, which this project uses,
  gives the ankles and waist roll/pitch 50 N·m. Unitree's own
  `g1_29dof_rev_1_0.urdf` lists 35 N·m for the same joints. The hardest
  recovered push (89 N forward) peaks at 26 N·m at the ankles. That is under
  both figures, so the difference hasn't decided any result yet, but it leaves
  less headroom than the model suggests.
- **Uniform joint parameters.** Every joint has the same armature (0.01 kg m²)
  and Coulomb friction (0.3 N m). The MJX variant uses per-joint armature
  values derived from the motor specs.
- **No hands.** The 29-DOF model ends in rigid rubber hand meshes, which are
  visual only. Grasping would need `g1_with_hands.xml`.
- **Point-contact feet.** Each foot touches the ground through four small
  spheres, so the support polygon is that rectangle. Ground reaction force is
  well defined, but there is no compliant sole.
- **No neck.** The head is part of the torso mesh, so the head camera turns
  only with the waist (yaw ±60° as configured, pitch and roll ±0.52 rad).
- **IMU noise attributes are not used.** The upstream XML declares gyro and
  accelerometer sensors with `noise` values, but MuJoCo does not apply them.
  The sensor layer adds its own noise and biases ([estimation.md](estimation.md)).
