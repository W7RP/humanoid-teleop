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
class SceneConfig:
    floor_size: float
    floor_friction: float


@dataclass(frozen=True)
class ViewerConfig:
    width: int
    height: int
    frame_rate: float
    max_steps_per_frame: int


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
    scene: SceneConfig
    viewer: ViewerConfig
    third_person_camera: ThirdPersonCameraConfig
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
    config = _build(AppConfig, raw, "", config_path.parent)
    _validate(config)
    return config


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
    if config.viewer.width <= 0 or config.viewer.height <= 0:
        raise ConfigError("viewer.width and viewer.height must be positive")
    if config.viewer.frame_rate <= 0.0:
        raise ConfigError("viewer.frame_rate must be positive")
    if config.viewer.max_steps_per_frame < 1:
        raise ConfigError("viewer.max_steps_per_frame must be at least 1")
    if config.third_person_camera.distance <= 0.0:
        raise ConfigError("third_person_camera.distance must be positive")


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
    if hint is Path:
        if not isinstance(value, str):
            raise ConfigError(f"{where}: expected a path string")
        path = Path(value)
        return path if path.is_absolute() else (base_dir / path).resolve()
    if hint is float:
        # YAML writes 1.0 as a float but 1 as an int; both are valid floats.
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise ConfigError(f"{where}: expected a number, got {value!r}")
        return float(value)
    if hint is int or hint is str or hint is bool:
        if type(value) is not hint:
            raise ConfigError(f"{where}: expected {hint.__name__}, got {value!r}")
        return value
    if origin is Literal:
        allowed = typing.get_args(hint)
        if value not in allowed:
            raise ConfigError(f"{where}: expected one of {list(allowed)}, got {value!r}")
        return value
    if origin is tuple:
        args = typing.get_args(hint)
        if not isinstance(value, list) or len(value) != len(args):
            raise ConfigError(f"{where}: expected a list of {len(args)} values")
        return tuple(
            _coerce(arg, item, f"{where}[{i}]", base_dir)
            for i, (arg, item) in enumerate(zip(args, value, strict=True))
        )
    if isinstance(hint, types.UnionType):
        raise ConfigError(f"{where}: union types are not supported in config")
    raise ConfigError(f"{where}: unsupported config type {hint!r}")
