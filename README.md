# Humanoid Teleop

Personally my least favorite project despite what it took. The physics engine is pretty straightforward textbook stuff. The challenge is that humanoid robots fall over quite easily. Who woulda guessed that copying human movements with stiff joints was hard...

Uses a webcam and MediaPipe to drive a 33 kilogram Unitree G1 in MuJoCo with torque, balance, and walking controllers. Hand tracking lands within 3 to 6 millimeters median on synthetic operators, the balance controller survives an 89 newton forward push (versus 56 newtons with stiff joint PD), and it runs at 1.8x real time headless in Python.

Bottlenecks include walking on noisy simulated sensors instead of ground truth. Only 120 of 152 noisy runs stayed upright, turning and running still tip over a lot, and the state estimate drifts up to 9 centimeters after walking 2 to 3 meters.

![Demo](docs/images/demo.gif)
