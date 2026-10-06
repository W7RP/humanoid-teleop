from __future__ import annotations

import threading
from pathlib import Path

import cv2
import numpy as np
import pytest

from humanoid_teleop.common.errors import SourceError
from humanoid_teleop.perception.video_source import (
    ImageSequenceSource,
    OpenCVVideoSource,
    _LatestFrameGrabber,
    open_video_source,
)


def test_video_file_frames_are_rgb_with_file_timestamps(media: Path) -> None:
    source = open_video_source(str(media / "signer_upper_body.mp4"), 30.0, loop=False)
    assert isinstance(source, OpenCVVideoSource)
    assert not source.is_live
    assert source.frame_rate == pytest.approx(30.0)
    frames = []
    while (frame := source.read()) is not None:
        frames.append(frame)
    source.close()
    assert len(frames) == 90
    assert frames[0].image.shape == (270, 480, 3)
    assert frames[0].image.dtype == np.uint8
    assert frames[45].timestamp == pytest.approx(45 / 30)
    assert frames[45].index == 45


def test_looping_files_keep_time_increasing(media: Path) -> None:
    source = open_video_source(str(media / "no_person.mp4"), 30.0, loop=True)
    frames = [source.read() for _ in range(45)]
    source.close()
    assert all(f is not None for f in frames)
    times = [f.timestamp for f in frames if f is not None]
    assert np.all(np.diff(times) > 0)
    assert frames[30] is not None and frames[30].index == 0  # wrapped around


def test_image_sequence_plays_files_in_order(media: Path, tmp_path: Path) -> None:
    source = open_video_source(str(media / "signer_frames"), 10.0, loop=False)
    assert isinstance(source, ImageSequenceSource)
    frames = [source.read() for _ in range(4)]
    assert frames[3] is None
    assert [f.timestamp for f in frames[:3] if f] == pytest.approx([0.0, 0.1, 0.2])


def test_channel_order_is_rgb(tmp_path: Path) -> None:
    red_bgr = np.zeros((8, 8, 3), np.uint8)
    red_bgr[..., 2] = 255  # OpenCV stores BGR
    cv2.imwrite(str(tmp_path / "red.png"), red_bgr)
    frame = ImageSequenceSource(tmp_path, 30.0).read()
    assert frame is not None
    np.testing.assert_array_equal(frame.image[0, 0], [255, 0, 0])


@pytest.mark.parametrize("spec", ["no/such/file.mp4", "webcam:front"])
def test_bad_sources_raise_source_error(spec: str) -> None:
    with pytest.raises(SourceError):
        open_video_source(spec, 30.0, loop=False)


def test_empty_directory_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(SourceError, match="no images"):
        open_video_source(str(tmp_path), 30.0, loop=False)


class _FakeCapture:
    """Serves ``count`` frames (pixel value = frame number), then ends; or blocks."""

    def __init__(self, count: int, block: threading.Event | None = None) -> None:
        self._count, self._read, self._block = count, 0, block

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self._block is not None:
            self._block.wait()
            return False, None
        if self._read >= self._count:
            return False, None
        self._read += 1
        return True, np.full((4, 4, 3), self._read - 1, dtype=np.uint8)


def test_a_slow_reader_gets_the_newest_live_frame_not_a_backlog() -> None:
    grabber = _LatestFrameGrabber(_FakeCapture(5), opened=0.0)  # type: ignore[arg-type]
    grabber._thread.join(timeout=5.0)  # the camera has delivered everything
    frame = grabber.next_frame()
    assert frame is not None and frame.index == 4 and int(frame.image[0, 0, 0]) == 4
    assert grabber.dropped == 4
    assert grabber.next_frame() is None  # the source ended


def test_a_stalled_live_source_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_LatestFrameGrabber, "_WAIT_S", 0.05)
    release = threading.Event()
    grabber = _LatestFrameGrabber(_FakeCapture(0, block=release), opened=0.0)  # type: ignore[arg-type]
    with pytest.raises(SourceError, match="no frame"):
        grabber.next_frame()
    release.set()
    grabber.stop()
