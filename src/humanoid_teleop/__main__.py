"""Command-line entry point: ``python -m humanoid_teleop <command>``."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from pathlib import Path

from humanoid_teleop.common.config import AppConfig, as_filter_kind, load_config
from humanoid_teleop.common.errors import HumanoidTeleopError
from humanoid_teleop.common.logging import configure_logging


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="humanoid_teleop", description=__doc__)
    parser.add_argument("--config", type=Path, help="YAML config (default: config/default.yaml)")
    parser.add_argument("--log-level", help="override logging.level from the config")
    commands = parser.add_subparsers(dest="command", required=True)

    teleop_help = (
        "drive the upper body from a pose source: webcam:N, a video file, an image "
        "directory or synthetic:<motion>"
    )
    sandbox = commands.add_parser("sandbox", help="interactive PySide6 physics sandbox")
    sandbox.add_argument("--teleop", metavar="SOURCE", help=teleop_help)
    sandbox.add_argument(
        "--record", action="store_true", help="record from the start; saved when the window closes"
    )
    commands.add_parser("viewer", help="MuJoCo's native viewer (mouse perturbations)")
    commands.add_parser("info", help="print the robot model summary")

    headless = commands.add_parser("headless", help="run without graphics, logging status")
    headless.add_argument("--duration", type=float, default=3.0, help="sim seconds")
    headless.add_argument("--report-interval", type=float, default=0.25, help="sim seconds")
    headless.add_argument("--teleop", metavar="SOURCE", help=teleop_help)
    headless.add_argument("--record", action="store_true", help="save the run as a recording")

    replay = commands.add_parser("replay", help="play back a recording")
    replay.add_argument("recording", type=Path, help="a recording directory")
    replay.add_argument(
        "--headless",
        action="store_true",
        help="no window: replay as fast as possible and check it against the recording "
        "(exit 1 unless identical)",
    )
    replay.add_argument(
        "--allow-model-mismatch",
        action="store_true",
        help="replay even if the robot model files differ from the recording's",
    )

    pose = commands.add_parser("pose", help="human pose viewer (camera, video or synthetic)")
    pose.add_argument(
        "--source",
        help="webcam:N, a video file, an image directory, a stream URL or synthetic:<motion> "
        "(default: perception.default_source)",
    )
    pose.add_argument("--filter", help="none | exponential | one_euro (default: filter.kind)")
    pose.add_argument("--headless", action="store_true", help="no window: log results")
    pose.add_argument("--max-frames", type=int, help="headless: stop after this many frames")

    commands.add_parser("fetch-models", help="download and verify the pose model")

    snapshot = commands.add_parser("snapshot", help="render a robot view to PNG")
    snapshot.add_argument("--time", type=float, default=0.0, help="sim seconds to run first")
    snapshot.add_argument(
        "--view", choices=("third", "first"), default="third", help="observer or head camera"
    )
    snapshot.add_argument("--output", type=Path, required=True)

    render = commands.add_parser(
        "render", help="teleoperate from a source and save the observer view as a video"
    )
    render.add_argument("--teleop", metavar="SOURCE", required=True, help=teleop_help)
    render.add_argument("--duration", type=float, required=True, help="sim seconds of video")
    render.add_argument("--start", type=float, default=0.0, help="sim seconds to run first")
    render.add_argument("--fps", type=float, default=30.0, help="video frame rate")
    render.add_argument("--output", type=Path, required=True, help="an .mp4 path")
    return parser


def _print_info(config: AppConfig) -> int:
    from humanoid_teleop.simulation.environment import build_world
    from humanoid_teleop.simulation.robot import describe_robot

    model = build_world(config.simulation, config.scene, config.viewer, config.head_camera)
    robot = describe_robot(model)
    print(f"model:      {config.simulation.model_path}")
    print(f"base body:  {robot.base_body}")
    print(f"total mass: {robot.total_mass:.2f} kg")
    print(f"timestep:   {model.opt.timestep} s")
    print(f"{'joint':<28}{'range (rad)':>22}{'torque (N m)':>14}")
    for joint in robot.joints:
        low, high = joint.position_range
        print(f"{joint.name:<28}{low:>10.3f} .. {high:>7.3f}{joint.torque_limit:>14.1f}")
    return 0


def _run_pose(config: AppConfig, args: argparse.Namespace) -> int:
    from humanoid_teleop.app import application

    source = args.source or config.perception.default_source
    kind = as_filter_kind(args.filter or config.filter.kind)
    if args.headless:
        return application.run_pose_headless(config, source, kind, args.max_frames)
    return application.run_pose_viewer(config, source, kind)


def _dispatch(command: str, config: AppConfig, args: argparse.Namespace) -> int:
    # Imported here so that `info` and argument errors never load Qt or MediaPipe.
    from humanoid_teleop.app import application

    handlers: dict[str, Callable[[], int]] = {
        "sandbox": lambda: application.run_sandbox(config, args.teleop, args.record),
        "viewer": lambda: application.run_native_viewer(config),
        "info": lambda: _print_info(config),
        "headless": lambda: application.run_headless(
            config, args.duration, args.report_interval, args.teleop, args.record
        ),
        "replay": lambda: application.run_replay(
            config, args.recording, args.headless, args.allow_model_mismatch
        ),
        "pose": lambda: _run_pose(config, args),
        "fetch-models": lambda: application.fetch_models(config),
        "snapshot": lambda: application.run_snapshot(config, args.time, args.output, args.view),
        "render": lambda: application.run_render(
            config, args.teleop, args.duration, args.output, fps=args.fps, start=args.start
        ),
    }
    return handlers[command]()


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        config = load_config(args.config)
        configure_logging(args.log_level or config.logging.level, config.logging.format)
        return _dispatch(args.command, config, args)
    except HumanoidTeleopError as exc:
        # Logging may not be configured yet (the config itself can be the problem).
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
