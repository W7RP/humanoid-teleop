"""What the controllers are told about the robot: the estimate, or ground truth.

Every control step the sensors are read and the estimator updated, whichever
source the controllers get, so the estimate's error is always visible.
"""

from __future__ import annotations

from humanoid_teleop.common.config import StateSource
from humanoid_teleop.common.types import RobotState
from humanoid_teleop.estimation.state_estimator import StateEstimator
from humanoid_teleop.simulation.mujoco_sim import MujocoSimulation
from humanoid_teleop.simulation.sensors import SensorReadings, SensorSuite


class StateProvider:
    def __init__(
        self,
        sim: MujocoSimulation,
        sensors: SensorSuite,
        estimator: StateEstimator,
        source: StateSource,
    ) -> None:
        self._sim = sim
        self.sensors = sensors
        self.estimator = estimator
        self.source: StateSource = source
        self.readings: SensorReadings | None = None
        self.truth: RobotState | None = None
        self.estimate: RobotState | None = None

    def reset(self) -> None:
        self.sensors.reset()
        self.estimator.reset()
        self.readings = self.truth = self.estimate = None

    def sense(self) -> RobotState:
        self.truth = self._sim.state()
        self.readings = self.sensors.read(self.truth)
        self.estimate = self.estimator.update(self.readings)
        return self.estimate if self.source == "estimated" else self.truth
