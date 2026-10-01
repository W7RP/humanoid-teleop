"""Command-line entry point: ``python -m humanoid_teleop <command>``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from humanoid_teleop.common.config import AppConfig, load_config
from humanoid_teleop.common.errors import HumanoidTeleopError
from humanoid_teleop.common.logging import configure_logging


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="humanoid_teleop", description=__doc__)
    parser.add_argument("--config", type=Path, help="YAML config (default: config/default.yaml)")
    parser.add_argument("--log-level", help="override logging.level from the config")
    commands = parser.add_subparsers(dest="command", required=True)

    commands.add_parser("sandbox", help="interactive PySide6 physics sandbox")
    commands.add_parser("viewer", help="MuJoCo's native viewer (mouse perturbations)")
    commands.add_parser("info", help="print the robot model summary")

    headless = commands.add_parser("headless", help="run without graphics, logging status")
    headless.add_argument("--duration", type=float, default=3.0, help="sim seconds")
    headless.add_argument("--report-interval", type=float, default=0.25, help="sim seconds")

    snapshot = commands.add_parser("snapshot", help="render the third-person view to PNG")
    snapshot.add_argument("--time", type=float, default=0.0, help="sim seconds to run first")
    snapshot.add_argument("--output", type=Path, required=True)
    return parser


def _print_info(config: AppConfig) -> int:
    from humanoid_teleop.simulation.environment import build_world
    from humanoid_teleop.simulation.robot import RobotDescription

    model = build_world(config.simulation, config.scene, config.viewer)
    robot = RobotDescription.from_model(model)
    print(f"model:      {config.simulation.model_path}")
    print(f"base body:  {robot.base_body}")
    print(f"total mass: {robot.total_mass:.2f} kg")
    print(f"timestep:   {model.opt.timestep} s")
    print(f"{'joint':<28}{'range (rad)':>22}{'torque (N m)':>14}")
    for joint in robot.joints:
        low, high = joint.position_range
        print(f"{joint.name:<28}{low:>10.3f} .. {high:>7.3f}{joint.torque_limit:>14.1f}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        config = load_config(args.config)
        configure_logging(args.log_level or config.logging.level, config.logging.format)

        from humanoid_teleop.app import application

        match args.command:
            case "sandbox":
                return application.run_sandbox(config)
            case "viewer":
                return application.run_native_viewer(config)
            case "info":
                return _print_info(config)
            case "headless":
                return application.run_headless(config, args.duration, args.report_interval)
            case "snapshot":
                return application.run_snapshot(config, args.time, args.output)
            case _:
                raise AssertionError(f"unhandled command {args.command}")
    except HumanoidTeleopError as exc:
        # Logging may not be configured yet (the config itself can be the problem).
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
