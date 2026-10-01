"""Locations inside the source checkout."""

from pathlib import Path

from humanoid_teleop.common.errors import ConfigError


def project_root() -> Path:
    """Return the repository root (the directory holding ``pyproject.toml``).

    The simulator runs from a source checkout: the robot model and default
    configuration live next to the package, not inside it.
    """
    root = Path(__file__).resolve().parents[3]
    if not (root / "pyproject.toml").is_file():
        raise ConfigError(
            f"could not locate the project root above {Path(__file__).resolve()}; "
            "pass an explicit --config path"
        )
    return root
