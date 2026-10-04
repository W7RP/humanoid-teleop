# Views

Milestone 7 gives the robot eyes. A camera in its head shows what it sees,
next to the operator's own video. The third-person observer view stays for
debugging gait, balance and falls.

![Split view: the operator reaches; below, the robot's head camera sees its own hand reach toward the table](images/views_split.png)

| Mode | Main view | Below it |
|---|---|---|
| **3rd person** | observer camera following the pelvis, with balance and footstep markers | operator video and intent (with teleop) |
| **1st person** | the head camera, at the main view's resolution | operator video and intent |
| **Split** (default) | observer camera | operator video, then the robot's POV, then intent |

Split is the layout the project brief sketches: the robot from outside above,
and the operator and the robot side by side below, each seeing their own
world. The **View** selector or the **V** key switches modes
(`viewer.view` picks the starting one). Without an operator the bottom row
holds only the POV in split mode, and disappears otherwise.

## The head camera

The G1 has no neck. Its head is part of the torso mesh, and the real robot
carries a depth camera in the face. The camera is added to the model at load
time, without editing the vendored XML:

| Setting | Value | Why |
|---|---|---|
| body | `torso_link` | the head is fixed to it |
| position | 8.5 cm forward, 40 cm up (torso frame) | just in front of the face, at eye height (1.23 m standing) |
| pitch | 25° down | sees a reaching hand and the floor from 0.9 m out |
| field of view | 60° vertical (85° horizontal at 640×400) | similar to the real camera's colour stream |
| image | 640×400 at 30 Hz | a camera's rate, not the UI's |

Since the camera rides on the torso:

- **LOOK turns the view.** The operator's head yaw drives the waist (Milestone 4),
  so looking left turns the camera left. A test checks the camera turns with
  the waist.
- **The robot sees its own hands.** Reaching forward brings the hand into the
  lower right of the image, as the split view above shows. A rendering test
  checks this.
- **Walking moves the view.** The torso sways with each step, and the camera
  with it. That is what a head-mounted camera on the real robot sees.

The POV is rendered with no markers, so it shows only what the camera would
see. `snapshot --view first` saves it headless.

![First person while walking: the head camera's view at full size](images/views_first.png)

## Something to look at

An empty floor makes a dull first-person view, so the scene now has static
props (`scene.props`: boxes, cylinders and spheres with a size, position,
heading and colour). There is a table with a crate on it, a bin, a post and
a ball. They are placed off to the sides, so the corridor straight ahead of
the start stays clear, and a test checks that. They collide like any other
geom, so walking into one is a real collision. The feet only sense the floor,
though: the props are obstacles, not terrain to stand on. The walking
envelope experiment removes them, so its long straight walks measure walking
and not collisions.

## Rendering cost

Every view is a full scene draw of the G1's 393k triangles. Under WSLg
(Mesa's D3D12 translation), a 1280×720 third-person frame costs about 17 ms,
and 24 ms while the robot walks and fills more of the frame. Only the views
on screen are drawn. The POV renderer, a second GL context, is created the
first time the POV is shown, and the POV panel redraws at its own 30 Hz.

The markers turned out to matter more than the second view:

| Change | 3rd person frame | Sandbox while walking (real-time factor) |
|---|---|---|
| balance + footstep markers as translucent capsules | 31 ms | 0.85 (3rd person), 0.65 (split) |
| POV panel at 30 Hz instead of every 60 Hz tick | | 0.74 (split) |
| markers as GL lines and opaque spheres | 24 ms (no marker cost) | **1.00** (3rd person), **0.88** (split) |

Each added geom is a draw call. Measured per 10 geoms: capsules 12 ms
(30 ms translucent), boxes 6 ms, spheres 5 ms, lines 4.6 ms. The support
polygon and footprints are now drawn with lines. A UI rate of 30 Hz instead
of 60 made no difference, since the render cost per frame sets the pace.
First-person mode runs at full real time because the robot is barely in its
own view.

## Limitations

- **One camera, colour only.** No depth image, no camera noise, distortion or
  exposure. Milestone 8 treats sensors properly.
- **Fixed to the torso.** No head pitch, so the robot can't look down at its
  feet or up. The view also inherits all of the torso's sway.
- **Split view isn't quite real time on WSLg.** Two renders per frame bring
  a walking robot to about 0.88×. The physics doesn't change, only how fast
  it plays. On a native GPU this cost is far smaller.
- **Props are static and few.** There is nothing movable to push or pick up
  yet, and the hands are rigid.
