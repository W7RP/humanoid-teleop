from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from humanoid_teleop.common.config import default_config_path, load_config
from humanoid_teleop.common.errors import ConfigError


def _default_raw() -> dict[str, Any]:
    raw: dict[str, Any] = yaml.safe_load(default_config_path().read_text())
    # Absolute so the copy works from any directory.
    raw["simulation"]["model_path"] = str(load_config().simulation.model_path)
    return raw


def _write(tmp_path: Path, raw: dict[str, Any]) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw))
    return path


def test_default_config_loads_with_typed_values() -> None:
    config = load_config()
    assert config.simulation.model_path.is_absolute()
    assert config.simulation.model_path.is_file()
    assert config.simulation.timestep == pytest.approx(0.002)
    assert config.simulation.gravity == (0.0, 0.0, -9.81)
    assert isinstance(config.viewer.width, int)


def test_relative_paths_resolve_against_config_directory(tmp_path: Path) -> None:
    raw = _default_raw()
    model = Path(raw["simulation"]["model_path"])
    (tmp_path / "nested").mkdir()
    link = tmp_path / "robot.xml"
    link.symlink_to(model)
    raw["simulation"]["model_path"] = "../robot.xml"
    config = load_config(_write(tmp_path / "nested", raw))
    assert config.simulation.model_path == model.resolve()


def test_unknown_key_is_rejected(tmp_path: Path) -> None:
    raw = _default_raw()
    raw["simulation"]["timestpe"] = 0.001
    with pytest.raises(ConfigError, match="unknown keys"):
        load_config(_write(tmp_path, raw))


def test_missing_key_is_rejected(tmp_path: Path) -> None:
    raw = _default_raw()
    del raw["viewer"]["frame_rate"]
    with pytest.raises(ConfigError, match="missing keys"):
        load_config(_write(tmp_path, raw))


@pytest.mark.parametrize(
    ("section", "key", "value"),
    [
        ("simulation", "timestep", "fast"),
        ("simulation", "timestep", True),
        ("viewer", "width", 1280.5),
        ("simulation", "gravity", [0.0, -9.81]),
        ("logging", "format", "xml"),
    ],
)
def test_wrong_types_are_rejected(tmp_path: Path, section: str, key: str, value: object) -> None:
    raw = _default_raw()
    raw[section][key] = value
    with pytest.raises(ConfigError):
        load_config(_write(tmp_path, raw))


def test_integer_is_accepted_for_float(tmp_path: Path) -> None:
    raw = _default_raw()
    raw["third_person_camera"]["distance"] = 4
    config = load_config(_write(tmp_path, raw))
    assert config.third_person_camera.distance == 4.0
    assert isinstance(config.third_person_camera.distance, float)


@pytest.mark.parametrize(
    ("section", "key", "value"),
    [
        ("simulation", "timestep", 0.0),
        ("simulation", "model_path", "/nonexistent/robot.xml"),
        ("viewer", "max_steps_per_frame", 0),
        ("third_person_camera", "distance", -1.0),
        ("locomotion", "single_support", 0.0),
        ("locomotion", "early_touchdown", 1.0),
        ("locomotion", "min_step_width", 0.3),  # wider than step_width
        ("locomotion", "upper_smoothing", 0.0),
        ("viewer", "view", "sideways"),
        ("head_camera", "fovy_deg", 0.0),
        ("head_camera", "width", 0),
        ("sensors", "gyro_noise", -0.1),
        ("estimation", "contact_off_force", 50.0),  # above contact_on_force
        ("estimation", "state_source", "magic"),
    ],
)
def test_invalid_values_are_rejected(tmp_path: Path, section: str, key: str, value: object) -> None:
    raw = _default_raw()
    raw[section][key] = value
    with pytest.raises(ConfigError):
        load_config(_write(tmp_path, raw))


def test_missing_file_raises_config_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "absent.yaml")


def test_joint_rule_lists_are_parsed(tmp_path: Path) -> None:
    config = load_config()
    assert config.control.standing_posture[1].match == "knee"
    assert config.control.standing_posture[1].value == 0.4
    assert config.robot.velocity_limits[-1].match == ""


def test_control_rate_must_divide_the_physics_rate(tmp_path: Path) -> None:
    raw = _default_raw()
    raw["control"]["rate_hz"] = 300.0
    with pytest.raises(ConfigError, match="divide"):
        load_config(_write(tmp_path, raw))


def test_rule_list_items_are_validated(tmp_path: Path) -> None:
    raw = _default_raw()
    raw["control"]["posture_gains"].append({"match": "elbow", "kp": "stiff", "kd": 1.0})
    with pytest.raises(ConfigError, match=r"posture_gains\[6\]"):
        load_config(_write(tmp_path, raw))


def test_props_need_the_right_number_of_sizes_and_unique_names(tmp_path: Path) -> None:
    raw = _default_raw()
    raw["scene"]["props"][0]["size"] = [0.1, 0.2]  # a box takes three
    with pytest.raises(ConfigError, match="box takes 3"):
        load_config(_write(tmp_path, raw))
    raw = _default_raw()
    raw["scene"]["props"][1]["name"] = raw["scene"]["props"][0]["name"]
    with pytest.raises(ConfigError, match="unique"):
        load_config(_write(tmp_path, raw))


def test_config_survives_a_round_trip_through_plain_data(tmp_path: Path) -> None:
    import json

    from humanoid_teleop.common.config import config_from_dict, config_to_dict

    config = load_config()
    raw = json.loads(json.dumps(config_to_dict(config)))
    assert config_from_dict(raw, tmp_path) == config
