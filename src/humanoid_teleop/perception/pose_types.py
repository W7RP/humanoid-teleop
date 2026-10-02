"""The project's own pose representation, independent of any estimator.

Every estimator (MediaPipe, synthetic, a future one) produces ``PoseFrame``s.
Left and right are the person's own sides, not the image's.

Coordinate frames:

* ``image_points``: normalized image coordinates, x right in [0, 1], y down in
  [0, 1], as the camera sees it (not mirrored).
* ``world_points``: metres, origin at the hip midpoint, axes aligned with the
  camera: x right (image), y down (image), z away from the camera.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import IntEnum

import numpy as np

from humanoid_teleop.common.math import FloatArray


class Landmark(IntEnum):
    NOSE = 0
    LEFT_EYE = 1
    RIGHT_EYE = 2
    LEFT_EAR = 3
    RIGHT_EAR = 4
    LEFT_SHOULDER = 5
    RIGHT_SHOULDER = 6
    LEFT_ELBOW = 7
    RIGHT_ELBOW = 8
    LEFT_WRIST = 9
    RIGHT_WRIST = 10
    LEFT_HAND = 11  # index finger knuckle region
    RIGHT_HAND = 12
    LEFT_HIP = 13
    RIGHT_HIP = 14
    LEFT_KNEE = 15
    RIGHT_KNEE = 16
    LEFT_ANKLE = 17
    RIGHT_ANKLE = 18
    LEFT_HEEL = 19
    RIGHT_HEEL = 20
    LEFT_TOE = 21
    RIGHT_TOE = 22


NUM_LANDMARKS = len(Landmark)

L = Landmark
BONES: tuple[tuple[Landmark, Landmark], ...] = (
    (L.LEFT_SHOULDER, L.RIGHT_SHOULDER),
    (L.LEFT_HIP, L.RIGHT_HIP),
    (L.LEFT_SHOULDER, L.LEFT_HIP),
    (L.RIGHT_SHOULDER, L.RIGHT_HIP),
    (L.LEFT_SHOULDER, L.LEFT_ELBOW),
    (L.LEFT_ELBOW, L.LEFT_WRIST),
    (L.LEFT_WRIST, L.LEFT_HAND),
    (L.RIGHT_SHOULDER, L.RIGHT_ELBOW),
    (L.RIGHT_ELBOW, L.RIGHT_WRIST),
    (L.RIGHT_WRIST, L.RIGHT_HAND),
    (L.LEFT_HIP, L.LEFT_KNEE),
    (L.LEFT_KNEE, L.LEFT_ANKLE),
    (L.LEFT_ANKLE, L.LEFT_HEEL),
    (L.LEFT_HEEL, L.LEFT_TOE),
    (L.LEFT_ANKLE, L.LEFT_TOE),
    (L.RIGHT_HIP, L.RIGHT_KNEE),
    (L.RIGHT_KNEE, L.RIGHT_ANKLE),
    (L.RIGHT_ANKLE, L.RIGHT_HEEL),
    (L.RIGHT_HEEL, L.RIGHT_TOE),
    (L.RIGHT_ANKLE, L.RIGHT_TOE),
    (L.NOSE, L.LEFT_EYE),
    (L.NOSE, L.RIGHT_EYE),
    (L.LEFT_EYE, L.LEFT_EAR),
    (L.RIGHT_EYE, L.RIGHT_EAR),
)


def side_landmark(side: str, part: str) -> Landmark:
    """``side_landmark("LEFT", "ELBOW")`` -> ``Landmark.LEFT_ELBOW``."""
    return Landmark.__members__[f"{side.upper()}_{part.upper()}"]


def is_left(landmark: Landmark) -> bool:
    return landmark.name.startswith("LEFT_")


def is_right(landmark: Landmark) -> bool:
    return landmark.name.startswith("RIGHT_")


@dataclass(frozen=True)
class PoseFrame:
    """One pose observation (or the absence of one) at a point in time."""

    timestamp: float  # s, source time: video position, or seconds since a live source opened
    capture_time: float  # time.monotonic() when the frame was captured (for latency)
    detected: bool
    image_size: tuple[int, int]  # (width, height) in pixels
    image_points: FloatArray  # (NUM_LANDMARKS, 2)
    world_points: FloatArray  # (NUM_LANDMARKS, 3)
    confidence: FloatArray  # (NUM_LANDMARKS,) in [0, 1]
    stale: bool = False  # True when a filter is holding an earlier pose through a dropout

    @classmethod
    def missing(
        cls, timestamp: float, capture_time: float, image_size: tuple[int, int]
    ) -> PoseFrame:
        return cls(
            timestamp=timestamp,
            capture_time=capture_time,
            detected=False,
            image_size=image_size,
            image_points=np.full((NUM_LANDMARKS, 2), np.nan),
            world_points=np.full((NUM_LANDMARKS, 3), np.nan),
            confidence=np.zeros(NUM_LANDMARKS),
        )

    def with_points(self, image_points: FloatArray, world_points: FloatArray) -> PoseFrame:
        return replace(self, image_points=image_points, world_points=world_points)

    @property
    def mean_confidence(self) -> float:
        return float(self.confidence.mean()) if self.detected else 0.0
