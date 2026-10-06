"""Serve a Windows webcam to WSL as an MJPEG stream.

WSL2 reaches USB cameras through usbipd, which forwards a webcam's
isochronous transfers poorly: a LifeCam VX-5000 gave 1-3 fps that way. Run
this with Windows Python instead; WSL then reads the camera over the local
virtual network at its full rate:

    py -m pip install --user opencv-python
    py tools\\webcam_bridge.py --host 172.31.176.1

and in WSL: ``--teleop http://172.31.176.1:8090/stream``. The host is the
Windows side of the WSL network (``ip route | grep default`` in WSL), so the
camera is not served to the LAN.

Only the newest frame is kept and sent: a client that falls behind skips
frames instead of building up a backlog, which would add latency.
"""

from __future__ import annotations

import argparse
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2

BOUNDARY = "frame"
# Media Foundation: 16 fps from a LifeCam VX-5000 where DirectShow gave 4.
BACKENDS = {"msmf": cv2.CAP_MSMF, "dshow": cv2.CAP_DSHOW}


class LatestFrame:
    """The newest JPEG and its sequence number; readers wait for a newer one."""

    def __init__(self) -> None:
        self._condition = threading.Condition()
        self._jpeg = b""
        self._number = 0
        self.failed: str | None = None

    def publish(self, jpeg: bytes) -> None:
        with self._condition:
            self._jpeg, self._number = jpeg, self._number + 1
            self._condition.notify_all()

    def fail(self, reason: str) -> None:
        with self._condition:
            self.failed = reason
            self._condition.notify_all()

    def wait_newer(self, seen: int, timeout_s: float) -> tuple[int, bytes] | None:
        with self._condition:
            if not self._condition.wait_for(
                lambda: self._number > seen or self.failed is not None, timeout_s
            ):
                return None
            if self.failed is not None:
                return None
            return self._number, self._jpeg


def capture(args: argparse.Namespace, latest: LatestFrame, stop: threading.Event) -> None:
    camera = cv2.VideoCapture(args.camera, BACKENDS[args.backend])
    if not camera.isOpened():
        latest.fail(
            f"cannot open camera {args.camera}: in use by another app, or desktop apps "
            "are denied the camera (Settings > Privacy & security > Camera)"
        )
        return
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    camera.set(cv2.CAP_PROP_FPS, args.fps)
    params = [cv2.IMWRITE_JPEG_QUALITY, args.quality]
    frames, started = 0, time.monotonic()
    while not stop.is_set():
        ok, image = camera.read()
        if not ok:
            latest.fail("camera stopped delivering frames")
            break
        ok, jpeg = cv2.imencode(".jpg", image, params)
        if ok:
            latest.publish(jpeg.tobytes())
        frames += 1
        if frames % 150 == 0:
            rate = frames / (time.monotonic() - started)
            print(f"{frames} frames, {rate:.1f} fps, {image.shape[1]}x{image.shape[0]}", flush=True)
    camera.release()


def handler_for(latest: LatestFrame) -> type[BaseHTTPRequestHandler]:
    class StreamHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path != "/stream":
                self.send_error(404, "the stream is at /stream")
                return
            self.send_response(200)
            self.send_header("Content-Type", f"multipart/x-mixed-replace; boundary={BOUNDARY}")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            seen = 0
            try:
                while True:
                    newest = latest.wait_newer(seen, timeout_s=2.0)
                    if newest is None:
                        if latest.failed is not None:
                            return
                        continue
                    seen, jpeg = newest
                    self.wfile.write(
                        f"--{BOUNDARY}\r\nContent-Type: image/jpeg\r\n"
                        f"Content-Length: {len(jpeg)}\r\n\r\n".encode()
                    )
                    self.wfile.write(jpeg + b"\r\n")
            except (BrokenPipeError, ConnectionResetError):
                return  # the client went away

        def log_message(self, format: str, *args: object) -> None:
            print(f"{self.client_address[0]}: {format % args}", flush=True)

    return StreamHandler


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--host", required=True, help="address to serve on (the WSL adapter)")
    parser.add_argument("--port", type=int, default=8090)
    parser.add_argument("--camera", type=int, default=0, help="camera index")
    parser.add_argument("--backend", choices=sorted(BACKENDS), default="msmf")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--quality", type=int, default=80, help="JPEG quality, 1-100")
    args = parser.parse_args()
    latest, stop = LatestFrame(), threading.Event()
    grabber = threading.Thread(target=capture, args=(args, latest, stop), daemon=True)
    grabber.start()
    server = ThreadingHTTPServer((args.host, args.port), handler_for(latest))
    print(f"serving camera {args.camera} at http://{args.host}:{args.port}/stream", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
