"""A session that plays a recording back, step for step."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from humanoid_teleop.app.session import SimulationSession
from humanoid_teleop.common.config import config_from_dict, load_config
from humanoid_teleop.common.errors import ConfigError
from humanoid_teleop.recording import format as fmt
from humanoid_teleop.recording.format import RecordingError
from humanoid_teleop.recording.recorder import SessionRecorder, tree_sha256
from humanoid_teleop.recording.replay import Comparison, ReplayTeleopInput, compare
from humanoid_teleop.visualization.cameras import RendererFactory


@dataclass
class Replay:
    session: SimulationSession
    recording: fmt.Recording
    recorder: SessionRecorder  # the replay's own telemetry, to compare

    @property
    def finished(self) -> bool:
        return self.session.step >= self.recording.steps

    def run_to_end(self, chunk: int = 500) -> None:
        while not self.finished:
            self.session.advance(min(chunk, self.recording.steps - self.session.step))

    def comparison(self) -> Comparison:
        return compare(self.recording.telemetry, self.recorder.telemetry())


def open_replay(
    directory: Path,
    renderer_factory: RendererFactory | None = None,
    *,
    allow_model_mismatch: bool = False,
) -> Replay:
    """Load ``directory`` and set up a session that repeats it.

    The recorded config is used as is, except that a model path that doesn't
    exist here falls back to this checkout's model. A model whose files hash
    differently is refused unless ``allow_model_mismatch``: the replay would
    run, but not reproduce the recording.
    """
    recording = fmt.read(directory)
    try:
        config = config_from_dict(_with_local_model(recording.meta["config"]), directory)
    except ConfigError as exc:
        raise RecordingError(f"{directory}: recorded config is invalid here: {exc}") from exc
    model_hash = tree_sha256(config.simulation.model_path.parent)
    if model_hash != recording.meta.get("model_sha256") and not allow_model_mismatch:
        raise RecordingError(
            f"{directory}: recorded with a different robot model "
            f"({recording.meta.get('model_sha256', '?')[:12]}, here {model_hash[:12]})"
        )
    session = SimulationSession(config, renderer_factory)
    recorder = SessionRecorder()
    session.start_recording(recorder)
    if recording.meta.get("teleop_source") is not None:
        session.attach_teleop(ReplayTeleopInput(recording, config))
    session.play(recording.events)
    return Replay(session, recording, recorder)


def _with_local_model(raw: object) -> object:
    """The recorded config, with this checkout's model if the recorded path is absent."""
    if not isinstance(raw, dict):
        return raw
    simulation = raw.get("simulation")
    if isinstance(simulation, dict) and not Path(str(simulation.get("model_path"))).is_file():
        local = load_config().simulation.model_path
        return {**raw, "simulation": {**simulation, "model_path": str(local)}}
    return raw
