"""Entry points that assemble a session and hand it to a front end."""

from __future__ import annotations

import logging
import math
import os
import signal
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import mujoco
import mujoco.viewer

from humanoid_teleop.app.perception_pipeline import PerceptionPipeline, open_pose_source
from humanoid_teleop.app.perception_runner import PerceptionRunner
from humanoid_teleop.app.replay_session import open_replay
from humanoid_teleop.app.session import SessionStatus, SimulationSession
from humanoid_teleop.app.teleop_input import SimClockTeleopInput, ThreadedTeleopInput
from humanoid_teleop.common.config import AppConfig, FilterKind
from humanoid_teleop.common.errors import RenderingUnavailableError
from humanoid_teleop.common.logging import fields
from humanoid_teleop.motion.intent import PRIORITY
from humanoid_teleop.perception.pose_estimator import fetch_model
from humanoid_teleop.perception.video_source import RgbImage
from humanoid_teleop.recording.recorder import SessionRecorder
from humanoid_teleop.visualization.cameras import OffscreenRenderer, RendererFactory
from humanoid_teleop.visualization.pose_overlay import blank_canvas, draw_pose
from humanoid_teleop.visualization.video_frame import compose_frame

if TYPE_CHECKING:
    from PySide6.QtWidgets import QApplication

log = logging.getLogger(__name__)


def _renderer_factory(config: AppConfig) -> RendererFactory:
    def make(model: mujoco.MjModel, width: int, height: int) -> OffscreenRenderer:
        viewer = config.viewer
        return OffscreenRenderer(model, width, height, viewer.shadows, viewer.reflections)

    return make


# WSLg's Wayland compositor misplaces Qt's popup windows: combo-box lists
# opened behind the window and could not be reopened. Its X server handles
# them; Qt needs the system package libxcb-cursor0 for that, and falls back
# to Wayland without it. An explicit QT_QPA_PLATFORM always wins.
_WSL_QT_PLATFORMS = "xcb;wayland"


def _qt_application() -> QApplication:
    from PySide6.QtWidgets import QApplication

    if "WSL_DISTRO_NAME" in os.environ:
        os.environ.setdefault("QT_QPA_PLATFORM", _WSL_QT_PLATFORMS)
    app = QApplication(sys.argv[:1])
    log.info("qt platform", extra=fields(platform=app.platformName()))
    return app


def new_recording_path(config: AppConfig) -> Path:
    """A fresh directory name under ``recording.directory``, from the UTC time."""
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    path = config.recording.directory / stamp
    suffix = 1
    while path.exists():
        suffix += 1
        path = config.recording.directory / f"{stamp}-{suffix}"
    return path


def run_sandbox(config: AppConfig, teleop: str | None = None, record: bool = False) -> int:
    """Interactive PySide6 window, optionally teleoperated from a pose source.

    ``record``: record from the start; the recording is saved when the window closes.
    """
    # Imported here so headless commands never load Qt.
    from humanoid_teleop.visualization.ui.main_window import MainWindow

    app = _qt_application()
    # Ctrl+C in the terminal: a KeyboardInterrupt raised inside a Qt slot is
    # printed and swallowed, so quit explicitly. The handler runs on the next
    # Python callback, which the window's refresh timer provides.
    signal.signal(signal.SIGINT, lambda *_: app.quit())
    try:
        session = SimulationSession(config, renderer_factory=_renderer_factory(config))
    except RenderingUnavailableError as exc:
        log.error("offscreen rendering unavailable; showing status only", extra=fields(error=exc))
        session = SimulationSession(config)
    if teleop is not None:
        pipeline = PerceptionPipeline(open_pose_source(teleop, config), config, config.filter.kind)
        runner = PerceptionRunner(pipeline)
        runner.start()
        session.attach_teleop(ThreadedTeleopInput(runner, pipeline.source.description))
    if record:
        session.start_recording(SessionRecorder())
    window = MainWindow(
        session,
        config.viewer.frame_rate,
        config.disturbance,
        config.perception.landmark_confidence_threshold,
        view=config.viewer.view,
        pov_frame_rate=config.head_camera.frame_rate,
        new_recording=lambda: new_recording_path(config),
    )
    window.show()
    return app.exec()


def run_replay(
    config: AppConfig, directory: Path, headless: bool, allow_model_mismatch: bool = False
) -> int:
    """Play a recording back. Headless: as fast as possible, then check it
    against the recorded telemetry (exit 1 unless identical). Otherwise in the
    sandbox window, in real time, with the controls that would change it disabled."""
    if headless:
        replay = open_replay(directory, allow_model_mismatch=allow_model_mismatch)
        started = time.perf_counter()
        replay.run_to_end()
        result = replay.comparison()
        replay.session.close()
        log.info(
            "replay finished",
            extra=fields(
                steps=replay.recording.steps,
                wall_s=time.perf_counter() - started,
                exact=result.exact,
                max_qpos_error=result.max_position_error,
                first_divergence_step=result.first_divergence_step,
            ),
        )
        return 0 if result.exact else 1

    from humanoid_teleop.visualization.ui.main_window import MainWindow

    app = _qt_application()
    signal.signal(signal.SIGINT, lambda *_: app.quit())
    replay = open_replay(
        directory, _renderer_factory(config), allow_model_mismatch=allow_model_mismatch
    )
    replay.session.step_limit = replay.recording.steps
    window = MainWindow(
        replay.session,
        config.viewer.frame_rate,
        config.disturbance,
        config.perception.landmark_confidence_threshold,
        view=config.viewer.view,
        pov_frame_rate=config.head_camera.frame_rate,
        replay=replay,
    )
    window.show()
    return app.exec()


def run_headless(
    config: AppConfig,
    duration: float,
    report_interval: float,
    teleop: str | None = None,
    record: bool = False,
) -> int:
    """Run the configured controller as fast as possible and log status periodically.

    With ``teleop``, the pose source is stepped in simulated time, so the run
    is deterministic whatever the CPU speed. ``record`` saves the run.
    """
    session = SimulationSession(config)
    if teleop is not None:
        pipeline = PerceptionPipeline(open_pose_source(teleop, config), config, config.filter.kind)
        session.attach_teleop(SimClockTeleopInput(pipeline))
    if record:
        session.start_recording(SessionRecorder())
    sim = session.simulation
    steps_per_report = max(1, round(report_interval / sim.timestep))
    total_steps = math.ceil(duration / sim.timestep)
    started = time.perf_counter()
    for done in range(0, total_steps, steps_per_report):
        session.advance(min(steps_per_report, total_steps - done))
        status = session.status()
        log.info(
            "status",
            extra=fields(
                t=status.sim_time,
                base_z=status.base_height,
                tilt_deg=status.base_tilt_deg,
                grf_z=status.ground_force_n,
                balance=status.balance_status,
                margin_m=None if status.balance is None else status.balance.stability_margin,
                **_teleop_fields(status),
            ),
        )
    wall = time.perf_counter() - started
    if record:
        path = session.stop_recording(new_recording_path(config))
        log.info("recording saved", extra=fields(path=path))
    session.close()
    log.info(
        "headless run complete",
        extra=fields(sim_time=sim.time, wall_s=wall, speedup=sim.time / max(wall, 1e-9)),
    )
    return 0


def _teleop_fields(status: SessionStatus) -> dict[str, object]:
    teleop = status.teleop
    if teleop is None:
        return {}
    errors = {f"hand_err_{side}_mm": 1000 * e for side, e in teleop.hand_errors.items()}
    fields_: dict[str, object] = {"teleop": "on" if teleop.active else "idle", **errors}
    if teleop.intent is not None:
        command = teleop.locomotion
        fields_ |= {
            "intent": ",".join(sorted(i.value for i in teleop.intent.active)) or "IDLE",
            "cmd_v": command.forward_velocity,
            "cmd_vy": command.lateral_velocity,
            "cmd_yaw": command.yaw_rate,
            "crouch": teleop.intent.crouch_depth,
        }
    return fields_


def run_snapshot(config: AppConfig, sim_time: float, output: Path, view: str = "third") -> int:
    """Simulate until ``sim_time`` and save the third-person (or head camera) view as PNG."""
    from PySide6.QtGui import QImage

    session = SimulationSession(config, renderer_factory=_renderer_factory(config))
    sim = session.simulation
    session.advance(round(sim_time / sim.timestep))
    frame = session.render_first_person() if view == "first" else session.render_third_person()
    session.close()
    if frame is None:
        raise RenderingUnavailableError("snapshot session has no renderer")
    height, width, _ = frame.shape
    image = QImage(frame.data, width, height, 3 * width, QImage.Format.Format_RGB888)
    output.parent.mkdir(parents=True, exist_ok=True)
    if not image.save(str(output)):
        log.error("could not write snapshot", extra=fields(path=output))
        return 1
    log.info("snapshot written", extra=fields(path=output, sim_time=sim.time))
    return 0


def run_render(
    config: AppConfig, teleop: str, duration: float, output: Path, *, fps: float, start: float
) -> int:
    """Teleoperate from ``teleop`` and write the observer view, operator inset, to a video.

    The pose source is stepped in simulated time, as in ``headless``, so the
    same source gives the same video on every run. Frames are taken every
    1/``fps`` simulated seconds from ``start`` to ``start + duration``. The
    file is MPEG-4 Part 2, the encoder OpenCV ships with; browsers need it
    converted to H.264.
    """
    session = SimulationSession(config, renderer_factory=_renderer_factory(config))
    pipeline = PerceptionPipeline(open_pose_source(teleop, config), config, config.filter.kind)
    session.attach_teleop(SimClockTeleopInput(pipeline))
    viewer = config.viewer
    output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(output), cv2.VideoWriter.fourcc(*"mp4v"), fps, (viewer.width, viewer.height)
    )
    try:
        if not writer.isOpened():
            log.error("could not open the video for writing", extra=fields(path=output))
            return 1
        timestep = session.simulation.timestep
        for index in range(round(duration * fps)):
            target_step = round((start + index / fps) / timestep)
            session.advance(target_step - session.step)
            frame = _video_frame(session, config.perception.landmark_confidence_threshold)
            writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    finally:
        writer.release()
        session.close()
    log.info("video written", extra=fields(path=output, frames=round(duration * fps), fps=fps))
    return 0


def _video_frame(session: SimulationSession, pose_threshold: float) -> RgbImage:
    robot = session.render_third_person()
    if robot is None:
        raise RenderingUnavailableError("render session has no renderer")
    teleop = session.status().teleop
    if teleop is None or teleop.perception is None:
        return compose_frame(robot, None, "operator: waiting for a pose")
    perception = teleop.perception
    sample = perception.sample.frame
    image = sample.image if sample is not None else blank_canvas(*perception.raw.image_size)
    intents = teleop.intent.active if teleop.intent is not None else frozenset()
    names = [intent.value for intent in PRIORITY if intent in intents] or ["IDLE"]
    label = "operator: " + " + ".join(names)
    return compose_frame(robot, draw_pose(image, perception.filtered, pose_threshold), label)


def run_native_viewer(config: AppConfig) -> int:
    """MuJoCo's own viewer: useful for poking the passive robot with the mouse.

    Double-click a body, then Ctrl + right-drag to apply a force to it.
    """
    session = SimulationSession(config)
    sim = session.simulation
    frame_period = 1.0 / config.viewer.frame_rate
    session.start()
    with mujoco.viewer.launch_passive(sim.model, sim.data) as viewer:
        last = time.perf_counter()
        try:
            while viewer.is_running():
                now = time.perf_counter()
                with viewer.lock():
                    session.tick(now - last)
                last = now
                viewer.sync()
                time.sleep(max(0.0, frame_period - (time.perf_counter() - now)))
        except KeyboardInterrupt:
            log.info("viewer interrupted")
    return 0


def run_pose_viewer(config: AppConfig, source: str, filter_kind: FilterKind) -> int:
    """The human-pose window: source -> MediaPipe -> filter -> skeleton."""

    from humanoid_teleop.visualization.ui.pose_window import PoseWindow

    app = _qt_application()
    signal.signal(signal.SIGINT, lambda *_: app.quit())
    pipeline = PerceptionPipeline(open_pose_source(source, config), config, filter_kind)
    runner = PerceptionRunner(pipeline)
    runner.start()
    synthetic = config.synthetic
    window = PoseWindow(
        runner,
        description=pipeline.source.description,
        filter_kind=filter_kind,
        canvas_size=(synthetic.image_width, synthetic.image_height),
        confidence_threshold=config.perception.landmark_confidence_threshold,
        frame_rate=config.viewer.frame_rate,
    )
    window.show()
    return app.exec()


def run_pose_headless(
    config: AppConfig, source: str, filter_kind: FilterKind, max_frames: int | None
) -> int:
    """Process a pose source as fast as possible and log detection and angles."""
    pipeline = PerceptionPipeline(open_pose_source(source, config), config, filter_kind)
    frames = detected = skeletons = 0
    started = time.perf_counter()
    try:
        while max_frames is None or frames < max_frames:
            result = pipeline.step()
            if result is None:
                break
            frames += 1
            detected += result.raw.detected
            if result.skeleton is not None:
                skeletons += 1
                if frames % 30 == 1:
                    angles = {
                        k: round(math.degrees(v), 1)
                        for k, v in result.skeleton.angles.as_dict().items()
                        if not math.isnan(v)
                    }
                    log.info("skeleton", extra=fields(t=result.raw.timestamp, **angles))
    finally:
        pipeline.close()
    wall = time.perf_counter() - started
    log.info(
        "pose run complete",
        extra=fields(
            frames=frames,
            detected=detected,
            skeletons=skeletons,
            fps=frames / max(wall, 1e-9),
        ),
    )
    return 0


def fetch_models(config: AppConfig) -> int:
    fetch_model(config.perception)
    return 0
