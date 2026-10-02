"""Video sources: webcams, network streams, video files and image sequences.

Every source yields RGB frames with two clocks:

* ``timestamp``: source time in seconds. For files and image sequences it is
  frame index / frame rate, so a recording replays with its own timing however
  fast it is processed. For live sources it is seconds since the source opened.
* ``capture_time``: ``time.monotonic()`` when the frame was obtained, used to
  measure processing latency.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np
from numpy.typing import NDArray

from humanoid_teleop.common.errors import SourceError
from humanoid_teleop.common.logging import fields

log = logging.getLogger(__name__)

RgbImage = NDArray[np.uint8]
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp")
_LIVE_PREFIXES = ("http://", "https://", "rtsp://", "rtmp://", "udp://", "tcp://")


@dataclass(frozen=True)
class VideoFrame:
    index: int
    timestamp: float
    capture_time: float
    image: RgbImage  # (height, width, 3) RGB

    @property
    def size(self) -> tuple[int, int]:
        height, width = self.image.shape[:2]
        return width, height


class VideoSource(Protocol):
    @property
    def description(self) -> str: ...

    @property
    def is_live(self) -> bool: ...

    @property
    def frame_rate(self) -> float | None: ...

    def read(self) -> VideoFrame | None:
        """The next frame, or None when the source is exhausted."""
        ...

    def close(self) -> None: ...


class OpenCVVideoSource:
    """A camera index, stream URL or video file read through OpenCV."""

    def __init__(self, target: int | str, live: bool, loop: bool = False) -> None:
        self._capture = cv2.VideoCapture(target)
        if not self._capture.isOpened():
            raise SourceError(f"could not open video source {target!r}")
        self._target = target
        self._live = live
        self._loop = loop and not live
        fps = float(self._capture.get(cv2.CAP_PROP_FPS))
        self._fps = fps if fps > 0.0 else None
        self._index = 0  # frames read so far, across loops: keeps timestamps increasing
        self._opened = time.monotonic()
        log.info(
            "video source opened",
            extra=fields(source=target, live=live, fps=self._fps),
        )

    @property
    def description(self) -> str:
        return f"{'live' if self._live else 'file'}: {self._target}"

    @property
    def is_live(self) -> bool:
        return self._live

    @property
    def frame_rate(self) -> float | None:
        return self._fps

    def read(self) -> VideoFrame | None:
        ok, frame = self._capture.read()
        if not ok and self._loop and self._index > 0:
            self._capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self._capture.read()
        if not ok:
            return None
        now = time.monotonic()
        timestamp = now - self._opened if self._live else self._file_time(self._index)
        position = int(self._capture.get(cv2.CAP_PROP_POS_FRAMES)) - 1
        self._index += 1
        rgb = np.asarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), dtype=np.uint8)
        return VideoFrame(index=max(position, 0), timestamp=timestamp, capture_time=now, image=rgb)

    def _file_time(self, frames_read: int) -> float:
        if self._fps is None:
            raise SourceError(f"video file {self._target!r} reports no frame rate")
        return frames_read / self._fps

    def close(self) -> None:
        self._capture.release()


class ImageSequenceSource:
    """Images in a directory, in name order, played at a fixed frame rate."""

    def __init__(self, directory: Path, frame_rate: float, loop: bool = False) -> None:
        self._paths = sorted(p for p in directory.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
        if not self._paths:
            raise SourceError(f"no images ({', '.join(IMAGE_SUFFIXES)}) in {directory}")
        self._directory = directory
        self._fps = frame_rate
        self._loop = loop
        self._read = 0

    @property
    def description(self) -> str:
        return f"images: {self._directory} ({len(self._paths)} frames)"

    @property
    def is_live(self) -> bool:
        return False

    @property
    def frame_rate(self) -> float | None:
        return self._fps

    def read(self) -> VideoFrame | None:
        if self._read >= len(self._paths) and not self._loop:
            return None
        index = self._read % len(self._paths)
        image = cv2.imread(str(self._paths[index]), cv2.IMREAD_COLOR)
        if image is None:
            raise SourceError(f"could not read image {self._paths[index]}")
        frame = VideoFrame(
            index=index,
            timestamp=self._read / self._fps,
            capture_time=time.monotonic(),
            image=np.asarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), dtype=np.uint8),
        )
        self._read += 1
        return frame

    def close(self) -> None:
        pass


def open_video_source(spec: str, image_sequence_fps: float, loop: bool) -> VideoSource:
    """Open a source from a spec string (see ``perception.default_source`` in the config)."""
    if spec.startswith("webcam:"):
        index = spec.removeprefix("webcam:")
        if not index.isdigit():
            raise SourceError(f"webcam source needs a camera index, e.g. webcam:0 (got {spec!r})")
        return OpenCVVideoSource(int(index), live=True)
    if spec.startswith(_LIVE_PREFIXES):
        return OpenCVVideoSource(spec, live=True)
    path = Path(spec).expanduser()
    if path.is_dir():
        return ImageSequenceSource(path, image_sequence_fps, loop=loop)
    if path.is_file():
        return OpenCVVideoSource(str(path), live=False, loop=loop)
    raise SourceError(f"no such video file, directory or source: {spec!r}")
