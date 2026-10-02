"""Rebuild the small test videos in tests/fixtures/media from their sources.

Each source is downloaded from Wikimedia Commons, checked against a pinned
SHA-256, then trimmed and downscaled. The outputs are committed; this script
documents exactly how they were made and lets anyone regenerate them.

Run: uv run python scripts/make_fixtures.py
"""

from __future__ import annotations

import hashlib
import sys
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2

OUT = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "media"
USER_AGENT = "humanoid-teleop-fixtures/1.0"


@dataclass(frozen=True)
class Clip:
    output: str
    url: str
    sha256: str
    first_frame: int
    num_frames: int
    width: int


CLIPS = (
    # CC0, "Alphabets - Ghanaian Sign Language": front-facing upper body, arms raised.
    Clip(
        "signer_upper_body.mp4",
        "https://upload.wikimedia.org/wikipedia/commons/d/d8/Alphabets_-_Ghanaian_Sign_Language.webm",
        "fe1e673df3cd854aaea3214a6c2bb51344ec120a4162a024e5a752d698fa0d27",
        first_frame=930,
        num_frames=90,
        width=480,
    ),
    # CC BY 3.0, FitnessScape, "Squat - exercise demonstration video": full body
    # from behind, one complete squat (knee flexion ~3 -> ~60 -> ~3 degrees).
    Clip(
        "squat_full_body.mp4",
        "https://upload.wikimedia.org/wikipedia/commons/5/5c/Squat_-_exercise_demonstration_video.webm",
        "2440985661c3533a4ce78472b0f4577dbdf023aff3f8f9a225bbb5ff8071b1e9",
        first_frame=0,
        num_frames=105,
        width=480,
    ),
    # CC0, "Jumping jack slow motion": an ant on concrete. No person: a negative case.
    Clip(
        "no_person.mp4",
        "https://upload.wikimedia.org/wikipedia/commons/5/53/Jumping_jack_slow_motion.webm",
        "35f15e2ecda4fc7513d920d7ed6e96219dce17f5ca9b2b8d19f2d05b1138f1c5",
        first_frame=0,
        num_frames=30,
        width=320,
    ),
)
SEQUENCE_FROM = "signer_upper_body.mp4"
SEQUENCE_FRAMES = (0, 30, 60)


def _download(url: str, sha256: str, directory: Path) -> Path:
    path = directory / url.rsplit("/", 1)[-1]
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request) as response:
        path.write_bytes(response.read())
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != sha256:
        raise SystemExit(f"checksum mismatch for {url}: {digest}")
    return path


def _transcode(source: Path, clip: Clip) -> None:
    capture = cv2.VideoCapture(str(source))
    fps = capture.get(cv2.CAP_PROP_FPS)
    capture.set(cv2.CAP_PROP_POS_FRAMES, clip.first_frame)
    writer = None
    for _ in range(clip.num_frames):
        ok, frame = capture.read()
        if not ok:
            raise SystemExit(f"{source.name} ended early")
        height = round(frame.shape[0] * clip.width / frame.shape[1] / 2) * 2
        frame = cv2.resize(frame, (clip.width, height), interpolation=cv2.INTER_AREA)
        if writer is None:
            writer = cv2.VideoWriter(
                str(OUT / clip.output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (clip.width, height)
            )
        writer.write(frame)
    assert writer is not None
    writer.release()


def _image_sequence() -> None:
    directory = OUT / "signer_frames"
    directory.mkdir(exist_ok=True)
    capture = cv2.VideoCapture(str(OUT / SEQUENCE_FROM))
    for index in SEQUENCE_FRAMES:
        capture.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = capture.read()
        if not ok:
            raise SystemExit("could not read sequence frame")
        cv2.imwrite(str(directory / f"frame_{index:04d}.jpg"), frame)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        for clip in CLIPS:
            _transcode(_download(clip.url, clip.sha256, Path(tmp)), clip)
            print(f"wrote {clip.output}")
    _image_sequence()
    print("wrote signer_frames/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
