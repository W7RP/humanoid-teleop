"""Typed application configuration loaded from YAML.

The YAML file is the single source of tunable values: the dataclasses below
declare structure and types only, with no defaults. Loading validates that
every field is present, that no unknown keys exist (a typo must not silently
fall back to some value), and that values have the declared types.
"""

from __future__ import annotations

import dataclasses
import types
import typing
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import yaml

from humanoid_teleop.common.errors import ConfigError
from humanoid_teleop.common.paths import project_root


@dataclass(frozen=True)
class SimulationConfig:
    model_path: Path
    timestep: float
    gravity: tuple[float, float, float]
    initial_keyframe: str
    joint_limit_time_constant: float
    fall_height_threshold: float
    fall_tilt_threshold_deg: float


@dataclass(frozen=True)
class JointRule:
    """Assigns ``value`` to every joint whose name contains ``match`` (first rule wins)."""

    match: str
    value: float


@dataclass(frozen=True)
class FootConfig:
    body: str  # body whose sphere geoms are the foot's ground contacts
    ankle_pitch_joint: str
    ankle_roll_joint: str


@dataclass(frozen=True)
class RobotConfig:
    left_foot: FootConfig
    right_foot: FootConfig
    velocity_limits: tuple[JointRule, ...]
    torque_speed_knee_fraction: float


@dataclass(frozen=True)
class JointGainRule:
    match: str
    kp: float
    kd: float


@dataclass(frozen=True)
class BalanceConfig:
    dcm_gain: float
    support_margin: float
    min_com_height: float
    stable_dcm_error: float
    stable_com_speed: float


ControlMode = Literal["passive", "posture", "balance"]
CONTROL_MODES: tuple[ControlMode, ...] = typing.get_args(ControlMode)
ViewMode = Literal["third", "first", "split"]  # third-person, first-person, both
StateSource = Literal["ground_truth", "estimated"]
STATE_SOURCES: tuple[StateSource, ...] = typing.get_args(StateSource)
VIEW_MODES: tuple[ViewMode, ...] = typing.get_args(ViewMode)


@dataclass(frozen=True)
class ControlConfig:
    mode: ControlMode
    rate_hz: float
    standing_posture: tuple[JointRule, ...]
    crouch_posture: tuple[JointRule, ...]
    crouch_max_velocity: float
    posture_gains: tuple[JointGainRule, ...]
    balance_gains: tuple[JointGainRule, ...]
    balance: BalanceConfig


@dataclass(frozen=True)
class DisturbanceConfig:
    body: str
    duration: float
    small_force: float
    large_force: float


@dataclass(frozen=True)
class PerceptionConfig:
    default_source: str
    model_path: Path
    model_url: str
    model_sha256: str
    min_detection_confidence: float
    min_presence_confidence: float
    min_tracking_confidence: float
    landmark_confidence_threshold: float
    image_sequence_fps: float
    loop_files: bool


FilterKind = Literal["none", "exponential", "one_euro"]
FILTER_KINDS: tuple[FilterKind, ...] = typing.get_args(FilterKind)


def as_state_source(value: str) -> StateSource:
    """Validate a state source name coming from outside the config."""
    for source in STATE_SOURCES:
        if source == value:
            return source
    raise ConfigError(f"unknown state source {value!r}; choose from {list(STATE_SOURCES)}")


def as_filter_kind(value: str) -> FilterKind:
    """Validate a filter name coming from outside the config (CLI, UI)."""
    for kind in FILTER_KINDS:
        if kind == value:
            return kind
    raise ConfigError(f"unknown filter {value!r}; choose from {list(FILTER_KINDS)}")


@dataclass(frozen=True)
class FilterConfig:
    kind: FilterKind
    hold_time: float
    exponential_time_constant: float
    one_euro_min_cutoff: float
    one_euro_beta: float
    one_euro_derivative_cutoff: float


@dataclass(frozen=True)
class SyntheticConfig:
    frame_rate: float
    camera_distance: float
    focal_length: float
    image_width: int
    image_height: int
    world_noise: float
    image_noise: float
    seed: int


@dataclass(frozen=True)
class SkeletonConfig:
    min_torso_confidence: float
    upper_body_torso_ratio: float


@dataclass(frozen=True)
class ArmConfig:
    shoulder_body: str  # robot body whose origin stands in for the shoulder centre
    elbow_body: str
    hand_body: str
    hand_offset: tuple[float, float, float]  # hand point in the hand body's frame (m)


@dataclass(frozen=True)
class KeepOutConfig:
    body: str
    exit: Literal["side", "front"]  # the one direction goals are pushed out of this body


@dataclass(frozen=True)
class IKConfig:
    max_iterations: int
    tolerance: float
    restart_threshold: float
    damping: float
    posture_weight: float
    max_step: float
    limit_margin: float


@dataclass(frozen=True)
class RetargetingConfig:
    torso_body: str
    left_arm: ArmConfig
    right_arm: ArmConfig
    elbow_weight: float
    neutral_abduction_deg: float
    keep_out: tuple[KeepOutConfig, ...]
    keep_out_margin: float
    head_yaw_to_waist_yaw: float
    max_waist_yaw_deg: float
    torso_roll_gain: float
    torso_pitch_gain: float
    max_waist_lean_deg: float
    ik: IKConfig
    upper_body_joints: tuple[str, ...]
    target_max_velocity: float
    gravity_compensation: bool
    pose_timeout: float


@dataclass(frozen=True)
class TriggerConfig:
    """A scalar condition with hysteresis (enter/exit) and dwell times (s)."""

    enter: float
    exit: float
    on_time: float
    off_time: float


@dataclass(frozen=True)
class PointConfig:
    max_elbow_deg: float
    min_elevation_deg: float
    max_hand_speed: float  # m/s
    stillness_window: float  # s over which hand speed is measured
    on_time: float
    off_time: float


@dataclass(frozen=True)
class ReachConfig:
    min_forward: float  # hand ahead of the shoulder, fraction of arm length
    min_elevation_deg: float
    max_elevation_deg: float
    max_elbow_deg: float
    on_time: float
    off_time: float


@dataclass(frozen=True)
class IntentConfig:
    look: TriggerConfig  # |head yaw| (deg)
    turn: TriggerConfig  # |body yaw| (deg)
    turn_full_deg: float
    turn_max_deg: float  # |body yaw| beyond this is facing away, not turning
    max_yaw_rate: float  # rad/s
    strafe: TriggerConfig  # |sideways offset| (torso lengths)
    strafe_full: float
    max_lateral_velocity: float  # m/s
    calibration_time: float
    crouch: TriggerConfig  # smaller knee flexion of the two (deg)
    crouch_full_deg: float
    point: PointConfig
    reach: ReachConfig
    stop_on_time: float
    stop_off_time: float
    operator_lost_timeout: float
    feature_time_constant: float
    max_acceleration: float  # m/s^2, on the velocity commands
    max_yaw_acceleration: float  # rad/s^2


@dataclass(frozen=True)
class GaitConfig:
    signal_time_constant: float
    lift_band_deg: float
    min_steps: int
    step_timeout: float
    min_step_interval: float
    cadence_window: int
    run_enter_cadence: float
    run_exit_cadence: float
    backward_lean_deg: float
    speed_cadences: tuple[float, ...]  # steps/s
    speed_values: tuple[float, ...]  # m/s


@dataclass(frozen=True)
class EnvelopeConfig:
    forward_max: float  # m/s
    backward_max: float
    lateral_max: float
    yaw_rate_max: float  # rad/s
    turning_threshold: float  # rad/s: above it, the turning limits apply
    turning_forward_max: float  # m/s while turning (no backward or sideways)


@dataclass(frozen=True)
class LocomotionConfig:
    enabled: bool
    walk_height: float
    step_width: float
    single_support: float
    double_support: float
    swing_height: float
    swing_sink: float
    early_touchdown: float
    late_touchdown: float
    dcm_gain: float
    foot_placement_gain: float
    max_adjustment: float
    min_step_width: float
    adjustment_freeze: float
    cop_forward_offset: float
    cop_margin: float
    sole_depth: float
    com_offset_time_constant: float
    torso_pitch_gain: float
    step_velocity_change: tuple[float, float, float]
    start_threshold: float
    lower_time: float
    settle_time: float
    raise_time: float
    stop_tolerance: float
    leg_gains: tuple[JointGainRule, ...]
    upper_gains: tuple[JointGainRule, ...]  # waist and arms while walking (first match wins)
    upper_speed_cap: float  # rad/s: waist and arm targets move no faster while walking
    upper_smoothing: float  # s: low-pass time constant on waist and arm targets while walking
    stance_ankle_kp: float
    stance_ankle_kd: float
    ik_iterations: int
    ik_damping: float
    envelope: EnvelopeConfig


PropShape = Literal["box", "cylinder", "sphere"]
# Size parameters per shape, in MuJoCo's convention (half-sizes).
PROP_SIZES: dict[str, int] = {"box": 3, "cylinder": 2, "sphere": 1}


@dataclass(frozen=True)
class PropConfig:
    """A static object in the world: something to see and to bump into."""

    name: str
    shape: PropShape
    size: tuple[float, ...]  # box: half x, y, z; cylinder: radius, half height; sphere: radius
    position: tuple[float, float, float]  # m, centre
    yaw_deg: float
    rgba: tuple[float, float, float, float]


@dataclass(frozen=True)
class SceneConfig:
    floor_size: float
    floor_friction: float
    props: tuple[PropConfig, ...]


@dataclass(frozen=True)
class ViewerConfig:
    width: int
    height: int
    view: ViewMode  # what the main window shows at start
    shadows: bool
    reflections: bool
    frame_rate: float
    max_steps_per_frame: int


@dataclass(frozen=True)
class RecordingConfig:
    directory: Path  # where new recordings are written
    telemetry_rate_hz: float  # robot state samples per second, for checking a replay


@dataclass(frozen=True)
class SensorConfig:
    """Simulated sensors: what a real robot's software would get to read."""

    seed: int  # noise is drawn from a seeded generator, so runs are repeatable
    noise_scale: float  # multiplies every noise and bias term (0 = perfect sensors)
    gyro_sensor: str  # MuJoCo sensor names in the robot model (the pelvis IMU)
    accelerometer_sensor: str
    gyro_noise: float  # rad/s, per sample (std)
    gyro_bias: float  # rad/s, std of the constant bias drawn at each reset
    accel_noise: float  # m/s^2, per sample
    accel_bias: float  # m/s^2
    encoder_resolution: float  # rad, position quantization
    encoder_position_noise: float  # rad
    encoder_velocity_noise: float  # rad/s
    foot_force_noise: float  # N


@dataclass(frozen=True)
class EkfConfig:
    accel_noise: float  # m/s^2: accelerometer noise driving the prediction
    gyro_noise: float  # rad/s
    gyro_bias_walk: float  # rad/s/sqrt(s): how fast the gyro bias may wander
    foot_position_noise: float  # m: a stance foot stays put, to within this
    foot_velocity_noise: float  # m/s: leg-odometry velocity
    initial_tilt: float  # rad: uncertainty of the tilt at start
    initial_gyro_bias: float  # rad/s
    still_rate_noise: float  # rad/s: how still "standing still" is (zero-rate update)
    still_joint_speed: float  # rad/s: no joint faster than this counts as standing still
    still_rate_gate: float  # rad/s: nor the bias-corrected gyro


@dataclass(frozen=True)
class EstimationConfig:
    state_source: StateSource  # what the controllers are given
    contact_on_force: float  # N: a foot is in contact above this...
    contact_off_force: float  # ... and stays so until below this
    contact_filter_time: float  # s: low-pass on the foot force before thresholding
    ekf: EkfConfig


@dataclass(frozen=True)
class HeadCameraConfig:
    """The robot's first-person camera, fixed to a body (the G1 has no neck)."""

    body: str
    position: tuple[float, float, float]  # m, in the body's frame
    pitch_deg: float  # downward tilt from the body's forward (+x) axis
    fovy_deg: float  # vertical field of view
    width: int  # px of the rendered image
    height: int
    frame_rate: float  # Hz the POV panel is redrawn at (the main view follows viewer.frame_rate)


@dataclass(frozen=True)
class ThirdPersonCameraConfig:
    body: str
    distance: float
    azimuth: float
    elevation: float


@dataclass(frozen=True)
class LoggingConfig:
    level: str
    format: Literal["text", "json"]


@dataclass(frozen=True)
class AppConfig:
    simulation: SimulationConfig
    robot: RobotConfig
    control: ControlConfig
    disturbance: DisturbanceConfig
    perception: PerceptionConfig
    filter: FilterConfig
    synthetic: SyntheticConfig
    skeleton: SkeletonConfig
    retargeting: RetargetingConfig
    intent: IntentConfig
    gait: GaitConfig
    locomotion: LocomotionConfig
    scene: SceneConfig
    viewer: ViewerConfig
    third_person_camera: ThirdPersonCameraConfig
    head_camera: HeadCameraConfig
    sensors: SensorConfig
    estimation: EstimationConfig
    recording: RecordingConfig
    logging: LoggingConfig


def default_config_path() -> Path:
    return project_root() / "config" / "default.yaml"


def load_config(path: Path | None = None) -> AppConfig:
    """Load and validate a configuration file (the default one if ``path`` is None)."""
    config_path = (path or default_config_path()).resolve()
    try:
        raw = yaml.safe_load(config_path.read_text())
    except FileNotFoundError as exc:
        raise ConfigError(f"config file not found: {config_path}") from exc
    except yaml.YAMLError as exc:
        raise ConfigError(f"invalid YAML in {config_path}: {exc}") from exc
    return config_from_dict(raw, config_path.parent)


def config_from_dict(raw: object, base_dir: Path) -> AppConfig:
    """Build and validate a config from parsed data; relative paths resolve against ``base_dir``."""
    config = _build(AppConfig, raw, "", base_dir)
    _validate(config)
    return config


def config_to_dict(config: AppConfig) -> dict[str, Any]:
    """Plain data (paths as strings, tuples as lists) that ``config_from_dict`` reads back."""

    def plain(value: object) -> object:
        if dataclasses.is_dataclass(value) and not isinstance(value, type):
            return {f.name: plain(getattr(value, f.name)) for f in dataclasses.fields(value)}
        if isinstance(value, tuple | list):
            return [plain(item) for item in value]
        if isinstance(value, Path):
            return str(value)
        return value

    result = plain(config)
    assert isinstance(result, dict)
    return result


def _validate_estimation(sensors: SensorConfig, estimation: EstimationConfig) -> None:
    noise = (
        sensors.noise_scale,
        sensors.gyro_noise,
        sensors.gyro_bias,
        sensors.accel_noise,
        sensors.accel_bias,
        sensors.encoder_resolution,
        sensors.encoder_position_noise,
        sensors.encoder_velocity_noise,
        sensors.foot_force_noise,
    )
    if min(noise) < 0.0:
        raise ConfigError("sensor noise, bias and resolution values must be non-negative")
    if estimation.contact_filter_time < 0.0:
        raise ConfigError("estimation.contact_filter_time must be non-negative")
    if not 0.0 < estimation.contact_off_force < estimation.contact_on_force:
        raise ConfigError("estimation needs 0 < contact_off_force < contact_on_force")
    ekf = estimation.ekf
    values = (
        ekf.accel_noise,
        ekf.gyro_noise,
        ekf.gyro_bias_walk,
        ekf.foot_position_noise,
        ekf.foot_velocity_noise,
        ekf.initial_tilt,
        ekf.initial_gyro_bias,
        ekf.still_rate_noise,
        ekf.still_joint_speed,
        ekf.still_rate_gate,
    )
    if min(values) <= 0.0:
        raise ConfigError("estimation.ekf noise and uncertainty values must be positive")


def _validate_scene(scene: SceneConfig) -> None:
    names = [prop.name for prop in scene.props]
    if len(set(names)) != len(names):
        raise ConfigError("scene.props names must be unique")
    for prop in scene.props:
        if len(prop.size) != PROP_SIZES[prop.shape] or min(prop.size) <= 0.0:
            raise ConfigError(
                f"scene.props {prop.name!r}: a {prop.shape} takes "
                f"{PROP_SIZES[prop.shape]} positive size values"
            )


def _validate_views(config: AppConfig) -> None:
    viewer = config.viewer
    if viewer.width <= 0 or viewer.height <= 0:
        raise ConfigError("viewer.width and viewer.height must be positive")
    if viewer.frame_rate <= 0.0:
        raise ConfigError("viewer.frame_rate must be positive")
    if viewer.max_steps_per_frame < 1:
        raise ConfigError("viewer.max_steps_per_frame must be at least 1")
    if viewer.view not in VIEW_MODES:
        raise ConfigError(f"viewer.view must be one of {VIEW_MODES}, got {viewer.view!r}")
    if config.third_person_camera.distance <= 0.0:
        raise ConfigError("third_person_camera.distance must be positive")
    head = config.head_camera
    if not 0.0 < head.fovy_deg < 180.0 or min(head.width, head.height, head.frame_rate) <= 0:
        raise ConfigError("head_camera needs 0 < fovy_deg < 180, a size and a frame rate")


def _validate(config: AppConfig) -> None:
    sim = config.simulation
    if sim.timestep <= 0.0:
        raise ConfigError("simulation.timestep must be positive")
    if sim.joint_limit_time_constant <= 0.0:
        raise ConfigError("simulation.joint_limit_time_constant must be positive")
    if not 0.0 < sim.fall_tilt_threshold_deg <= 180.0:
        raise ConfigError("simulation.fall_tilt_threshold_deg must be in (0, 180]")
    if not sim.model_path.is_file():
        raise ConfigError(f"simulation.model_path does not exist: {sim.model_path}")
    _validate_views(config)
    _validate_scene(config.scene)
    _validate_estimation(config.sensors, config.estimation)
    if config.recording.telemetry_rate_hz <= 0.0:
        raise ConfigError("recording.telemetry_rate_hz must be positive")
    if not 0.0 <= config.robot.torque_speed_knee_fraction < 1.0:
        raise ConfigError("robot.torque_speed_knee_fraction must be in [0, 1)")
    if any(rule.value <= 0.0 for rule in config.robot.velocity_limits):
        raise ConfigError("robot.velocity_limits must be positive")
    _validate_control(config.control, sim.timestep)
    if config.disturbance.duration <= 0.0:
        raise ConfigError("disturbance.duration must be positive")
    _validate_perception(config)
    _validate_retargeting(config.retargeting)
    _validate_intent(config.intent, config.gait)
    _validate_locomotion(config.locomotion)
    if config.control.crouch_max_velocity <= 0.0:
        raise ConfigError("control.crouch_max_velocity must be positive")


def _validate_locomotion(loco: LocomotionConfig) -> None:
    positive = (
        "walk_height",
        "step_width",
        "single_support",
        "double_support",
        "swing_height",
        "dcm_gain",
        "max_adjustment",
        "min_step_width",
        "cop_margin",
        "sole_depth",
        "com_offset_time_constant",
        "lower_time",
        "settle_time",
        "raise_time",
        "ik_damping",
        "upper_speed_cap",
        "upper_smoothing",
    )
    for name in positive:
        if getattr(loco, name) <= 0.0:
            raise ConfigError(f"locomotion.{name} must be positive")
    if not 0.0 < loco.early_touchdown < 1.0 or not 0.0 < loco.adjustment_freeze <= 1.0:
        raise ConfigError("locomotion.early_touchdown and adjustment_freeze must be in (0, 1)")
    if loco.min_step_width >= loco.step_width:
        raise ConfigError("locomotion.min_step_width must be below step_width")
    for rule in (*loco.leg_gains, *loco.upper_gains):
        if rule.kp < 0.0 or rule.kd < 0.0:
            raise ConfigError(f"locomotion gains for {rule.match!r} must be non-negative")
    e = loco.envelope
    if min(e.forward_max, e.backward_max, e.lateral_max, e.yaw_rate_max) < 0.0:
        raise ConfigError("locomotion.envelope limits must be non-negative")


def _validate_intent(intent: IntentConfig, gait: GaitConfig) -> None:
    for name in ("look", "turn", "strafe", "crouch"):
        trigger: TriggerConfig = getattr(intent, name)
        if trigger.exit > trigger.enter or trigger.on_time < 0.0 or trigger.off_time < 0.0:
            raise ConfigError(f"intent.{name}: need exit <= enter and non-negative dwell times")
    if intent.turn_full_deg <= intent.turn.enter or intent.strafe_full <= intent.strafe.enter:
        raise ConfigError("intent turn_full_deg / strafe_full must exceed their enter thresholds")
    if not intent.turn_full_deg < intent.turn_max_deg <= 180.0:
        raise ConfigError("intent.turn_max_deg must be in (turn_full_deg, 180]")
    if intent.crouch_full_deg <= intent.crouch.exit:
        raise ConfigError("intent.crouch_full_deg must exceed crouch.exit")
    if intent.max_acceleration <= 0.0 or intent.max_yaw_acceleration <= 0.0:
        raise ConfigError("intent accelerations must be positive")
    if len(gait.speed_cadences) != len(gait.speed_values) or len(gait.speed_cadences) < 2:
        raise ConfigError("gait.speed_cadences and speed_values need equal length >= 2")
    if any(b <= a for a, b in zip(gait.speed_cadences, gait.speed_cadences[1:], strict=False)):
        raise ConfigError("gait.speed_cadences must be increasing")
    if gait.run_exit_cadence > gait.run_enter_cadence or gait.min_steps < 2:
        raise ConfigError("gait: run_exit_cadence <= run_enter_cadence and min_steps >= 2")


def _validate_retargeting(retargeting: RetargetingConfig) -> None:
    ik = retargeting.ik
    if ik.max_iterations < 1 or ik.tolerance <= 0.0 or ik.max_step <= 0.0:
        raise ConfigError("retargeting.ik needs max_iterations >= 1 and positive tolerance/step")
    if ik.damping < 0.0 or not 0.0 <= ik.posture_weight <= 1.0:
        raise ConfigError("retargeting.ik.damping must be >= 0 and posture_weight in [0, 1]")
    if retargeting.target_max_velocity <= 0.0 or retargeting.pose_timeout <= 0.0:
        raise ConfigError("retargeting target_max_velocity and pose_timeout must be positive")
    if retargeting.elbow_weight < 0.0:
        raise ConfigError("retargeting.elbow_weight must be non-negative")


def _validate_perception(config: AppConfig) -> None:
    perception = config.perception
    for name in (
        "min_detection_confidence",
        "min_presence_confidence",
        "min_tracking_confidence",
        "landmark_confidence_threshold",
    ):
        if not 0.0 <= getattr(perception, name) <= 1.0:
            raise ConfigError(f"perception.{name} must be in [0, 1]")
    if perception.image_sequence_fps <= 0.0:
        raise ConfigError("perception.image_sequence_fps must be positive")
    smoothing = config.filter
    if smoothing.hold_time < 0.0 or smoothing.exponential_time_constant <= 0.0:
        raise ConfigError("filter.hold_time must be >= 0 and the time constant positive")
    if smoothing.one_euro_min_cutoff <= 0.0 or smoothing.one_euro_derivative_cutoff <= 0.0:
        raise ConfigError("filter one_euro cutoffs must be positive")
    synthetic = config.synthetic
    if synthetic.frame_rate <= 0.0 or synthetic.camera_distance <= 0.0:
        raise ConfigError("synthetic.frame_rate and camera_distance must be positive")
    if synthetic.world_noise < 0.0 or synthetic.image_noise < 0.0:
        raise ConfigError("synthetic noise must be non-negative")


def control_decimation(rate_hz: float, timestep: float) -> int:
    """Physics steps per control step; the control rate must divide the physics rate."""
    if rate_hz <= 0.0:
        raise ConfigError("control.rate_hz must be positive")
    steps = 1.0 / (rate_hz * timestep)
    if abs(steps - round(steps)) > 1e-6 or round(steps) < 1:
        raise ConfigError(
            "control.rate_hz must divide the physics rate (1 / simulation.timestep) exactly"
        )
    return round(steps)


def _validate_control(control: ControlConfig, timestep: float) -> None:
    control_decimation(control.rate_hz, timestep)
    for rule in (*control.posture_gains, *control.balance_gains):
        if rule.kp < 0.0 or rule.kd < 0.0:
            raise ConfigError(f"control gains for {rule.match!r} must be non-negative")
    balance = control.balance
    if balance.support_margin < 0.0 or balance.min_com_height <= 0.0:
        raise ConfigError("control.balance margins and heights must be positive")


def _build[T](cls: type[T], raw: object, where: str, base_dir: Path) -> T:
    """Recursively construct dataclass ``cls`` from parsed YAML."""
    if not isinstance(raw, dict):
        raise ConfigError(f"{where or 'config'}: expected a mapping, got {type(raw).__name__}")
    hints = typing.get_type_hints(cls)
    fields = {f.name for f in dataclasses.fields(cls)}  # type: ignore[arg-type]
    unknown = set(raw) - fields
    if unknown:
        raise ConfigError(f"{where or 'config'}: unknown keys {sorted(unknown)}")
    missing = fields - set(raw)
    if missing:
        raise ConfigError(f"{where or 'config'}: missing keys {sorted(missing)}")
    values = {
        name: _coerce(hints[name], raw[name], f"{where}.{name}".lstrip("."), base_dir)
        for name in fields
    }
    return cls(**values)


def _coerce(hint: Any, value: object, where: str, base_dir: Path) -> object:
    origin = typing.get_origin(hint)
    if dataclasses.is_dataclass(hint):
        return _build(hint, value, where, base_dir)  # type: ignore[arg-type]
    if origin is tuple:
        return _coerce_tuple(hint, value, where, base_dir)
    if origin is Literal:
        allowed = typing.get_args(hint)
        if value not in allowed:
            raise ConfigError(f"{where}: expected one of {list(allowed)}, got {value!r}")
        return value
    if hint is Path:
        if not isinstance(value, str):
            raise ConfigError(f"{where}: expected a path string")
        path = Path(value)
        return path if path.is_absolute() else (base_dir / path).resolve()
    if isinstance(hint, types.UnionType):
        raise ConfigError(f"{where}: union types are not supported in config")
    return _coerce_scalar(hint, value, where)


def _coerce_scalar(hint: Any, value: object, where: str) -> object:
    if hint is float:
        # YAML writes 1.0 as a float but 1 as an int; both are valid floats.
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise ConfigError(f"{where}: expected a number, got {value!r}")
        return float(value)
    if hint in (int, str, bool):
        if type(value) is not hint:
            raise ConfigError(f"{where}: expected {hint.__name__}, got {value!r}")
        return value
    raise ConfigError(f"{where}: unsupported config type {hint!r}")


def _coerce_tuple(hint: Any, value: object, where: str, base_dir: Path) -> tuple[object, ...]:
    """``tuple[X, ...]`` is a list of any length; ``tuple[X, Y]`` has fixed length."""
    args = typing.get_args(hint)
    if not isinstance(value, list):
        raise ConfigError(f"{where}: expected a list")
    if args[-1] is Ellipsis:
        item_hints = [args[0]] * len(value)
    elif len(value) == len(args):
        item_hints = list(args)
    else:
        raise ConfigError(f"{where}: expected a list of {len(args)} values")
    return tuple(
        _coerce(item_hint, item, f"{where}[{i}]", base_dir)
        for i, (item_hint, item) in enumerate(zip(item_hints, value, strict=True))
    )
