"""Standing balance: measuring it, and keeping it with the ankle strategy.

Model: the linear inverted pendulum. With the centre of mass (COM) c at
height z above the ground and the centre of pressure (CoP) p,

    c'' = omega^2 (c - p),          omega = sqrt(g / z)

The divergent component of motion (DCM, or instantaneous capture point)

    xi = c + c' / omega

obeys xi' = omega (xi - p): it runs away from the CoP. The CoP can only lie
inside the support polygon, so a DCM outside the polygon cannot be stopped
without taking a step. That gives both the controller and the status:

    p_cmd = xi + (k / omega) (xi - xi_ref)   =>   xi' = -k (xi - xi_ref)

clamped to the polygon. Each foot realizes its share of the CoP shift through
ankle torques; with normal force F on a foot and the desired CoP offset d from
the ankle (in the foot frame), static equilibrium of the foot gives

    tau_pitch = F d_forward,        tau_roll = -F d_lateral.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from humanoid_teleop.common.config import BalanceConfig
from humanoid_teleop.common.math import FloatArray, tilt_angle
from humanoid_teleop.common.types import FootState, RobotState
from humanoid_teleop.control.support import (
    clamp_to_polygon,
    convex_hull,
    polygon_centroid,
    shrink,
    signed_distance,
)


class BalanceStatus(StrEnum):
    STABLE = "STABLE"  # DCM settled near its reference, COM nearly still
    RECOVERING = "RECOVERING"  # disturbed, but the DCM is inside the support polygon
    FALLING = "FALLING"  # DCM outside the polygon, or no foot on the ground
    WALKING = "WALKING"  # the walking controller owns balance (a static polygon test doesn't apply)
    FALLEN = "FALLEN"  # set by the session from ground truth, never by the controller


@dataclass(frozen=True)
class BalanceAssessment:
    """Balance quantities derived from a robot state (all world frame, xy unless noted)."""

    status: BalanceStatus
    support_polygon: FloatArray  # (N, 2); empty when airborne
    support_center: FloatArray
    com: FloatArray  # (3,)
    com_velocity: FloatArray  # (3,)
    omega: float  # pendulum natural frequency (1/s)
    dcm: FloatArray
    dcm_error: FloatArray  # dcm - support_center
    com_error: FloatArray  # com_xy - support_center
    stability_margin: float  # signed distance of the DCM to the polygon edge (m), + inside
    torso_tilt: float  # rad, base z-axis from vertical
    angular_velocity: FloatArray  # (3,) base frame
    feet_in_contact: tuple[bool, bool]


def assess_balance(state: RobotState, config: BalanceConfig, gravity: float) -> BalanceAssessment:
    contacts = [f.contact_points for f in state.feet if f.in_contact]
    com = state.center_of_mass
    com_velocity = state.center_of_mass_velocity
    if contacts:
        points = np.vstack(contacts)
        polygon = convex_hull(points[:, :2])
        center = polygon_centroid(polygon)
        ground = float(points[:, 2].mean())
    else:
        polygon = np.empty((0, 2))
        center = com[:2].copy()
        ground = 0.0
    omega = math.sqrt(gravity / max(float(com[2]) - ground, config.min_com_height))
    dcm = com[:2] + com_velocity[:2] / omega
    margin = signed_distance(dcm, polygon) if len(polygon) >= 3 else -math.inf
    dcm_error = dcm - center
    if margin < 0.0:
        status = BalanceStatus.FALLING
    elif (
        float(np.linalg.norm(dcm_error)) < config.stable_dcm_error
        and float(np.linalg.norm(com_velocity[:2])) < config.stable_com_speed
    ):
        status = BalanceStatus.STABLE
    else:
        status = BalanceStatus.RECOVERING
    return BalanceAssessment(
        status=status,
        support_polygon=polygon,
        support_center=center,
        com=com.copy(),
        com_velocity=com_velocity.copy(),
        omega=omega,
        dcm=dcm,
        dcm_error=dcm_error,
        com_error=com[:2] - center,
        stability_margin=margin,
        torso_tilt=tilt_angle(state.base_orientation),
        angular_velocity=state.base_angular_velocity.copy(),
        feet_in_contact=(state.feet[0].in_contact, state.feet[1].in_contact),
    )


@dataclass(frozen=True)
class AnkleJoints:
    pitch: int  # joint index in RobotDescription order
    roll: int


@dataclass(frozen=True)
class CopCommand:
    requested: FloatArray  # unconstrained DCM-feedback CoP
    applied: FloatArray  # clamped into the (shrunk) support polygon
    saturated: bool
    ankle_torques: FloatArray  # feedforward for every joint (non-ankle entries zero)


class StandingBalanceController:
    """Ankle strategy: DCM feedback to a CoP command, realized by ankle torques."""

    def __init__(
        self, config: BalanceConfig, ankles: tuple[AnkleJoints, AnkleJoints], num_joints: int
    ) -> None:
        self._config = config
        self._ankles = ankles
        self._num_joints = num_joints

    def command(self, state: RobotState, assessment: BalanceAssessment) -> CopCommand:
        torques = np.zeros(self._num_joints)
        if len(assessment.support_polygon) < 3:
            center = assessment.support_center
            return CopCommand(center, center, saturated=True, ankle_torques=torques)

        requested = assessment.dcm + (self._config.dcm_gain / assessment.omega) * (
            assessment.dcm_error
        )
        allowed = shrink(assessment.support_polygon, self._config.support_margin)
        applied = clamp_to_polygon(requested, allowed)
        saturated = not np.allclose(applied, requested)

        # Every foot on the ground shifts its own CoP by the same offset from
        # its centre, so the net CoP moves by that offset.
        offset = applied - assessment.support_center
        for foot, ankle in zip(state.feet, self._ankles, strict=True):
            if foot.in_contact:
                self._add_ankle_torque(torques, foot, ankle, offset)
        return CopCommand(requested, applied, saturated, torques)

    def _add_ankle_torque(
        self, torques: FloatArray, foot: FootState, ankle: AnkleJoints, offset: FloatArray
    ) -> None:
        polygon = convex_hull(foot.contact_points[:, :2])
        cop = clamp_to_polygon(
            polygon_centroid(polygon) + offset, shrink(polygon, self._config.support_margin)
        )
        d = cop - foot.position[:2]
        cos_yaw, sin_yaw = math.cos(foot.yaw), math.sin(foot.yaw)
        forward = cos_yaw * d[0] + sin_yaw * d[1]
        lateral = -sin_yaw * d[0] + cos_yaw * d[1]
        torques[ankle.pitch] += foot.normal_force * forward
        torques[ankle.roll] += -foot.normal_force * lateral


class RecoveryTracker:
    """Times disturbances: from leaving STABLE until STABLE again.

    Nothing counts until the robot has been STABLE once, so settling after a
    reset is not reported as a recovery. Walking is not a disturbance, and the
    settle after stopping starts over the same way.
    """

    def __init__(self) -> None:
        self._seen_stable = False
        self._disturbed_since: float | None = None
        self.last_recovery_time: float | None = None

    @property
    def disturbed(self) -> bool:
        return self._disturbed_since is not None

    def reset(self) -> None:
        self._seen_stable = False
        self._disturbed_since = None
        self.last_recovery_time = None

    def update(self, time: float, status: BalanceStatus) -> None:
        if status is BalanceStatus.WALKING:
            self._seen_stable = False
            self._disturbed_since = None
        elif status is BalanceStatus.STABLE:
            if self._disturbed_since is not None:
                self.last_recovery_time = time - self._disturbed_since
                self._disturbed_since = None
            self._seen_stable = True
        elif self._seen_stable and self._disturbed_since is None:
            self._disturbed_since = time
