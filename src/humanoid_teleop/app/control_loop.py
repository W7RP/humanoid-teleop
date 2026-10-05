"""The fixed-rate control loop: sense, compute, actuate, then step physics.

The controller runs every ``decimation`` physics steps and its torque
command is held in between, like a real joint-level bus.
"""

from __future__ import annotations

from collections.abc import Callable

from humanoid_teleop.common.types import LocomotionCommand, RobotState
from humanoid_teleop.control.controller import Controller, ControlOutput
from humanoid_teleop.control.targets import TeleopCommand
from humanoid_teleop.simulation.mujoco_sim import MujocoSimulation


class ControlLoop:
    def __init__(
        self,
        sim: MujocoSimulation,
        controller: Controller,
        decimation: int,
        observer: Callable[[ControlOutput], None] | None = None,
        sense: Callable[[], RobotState] | None = None,
    ) -> None:
        """``sense`` gives the controller its view of the robot (default: ground truth)."""
        self._sim = sim
        self._sense = sense or sim.state
        self._observer = observer
        self._decimation = decimation
        self.controller = controller
        self.command: TeleopCommand | None = None  # upper-body teleoperation, if any
        self.locomotion: LocomotionCommand | None = None  # walking velocity, if any
        self._phase = 0
        self._last: ControlOutput | None = None

    @property
    def last_output(self) -> ControlOutput | None:
        return self._last

    def reset(self) -> None:
        self._phase = 0
        self._last = None
        self.command = None
        self.locomotion = None
        self.controller.reset()

    def run(self, num_steps: int) -> None:
        for _ in range(num_steps):
            if self._phase == 0:
                self._last = self.controller.compute(self._sense(), self.command, self.locomotion)
                self._sim.set_joint_torques(self._last.torques)
                if self._observer is not None:
                    self._observer(self._last)
            self._sim.step()
            self._phase = (self._phase + 1) % self._decimation
