"""Latest wrist and base camera frames over HTTP, for off-robot snapshots.

Runs on the robot computer (NUC).
Run it on the NUC (`.tmuxinator.yml` does), from the repo folder:

  python scripts/run_robot_image_server.py

    GET /wrist, GET /base  ->  200 image/jpeg (the newest frame)
                           ->  503 when that camera has no fresh frame
    GET /                  ->  JSON: seconds since each camera's last frame (null: none
    yet)

Each camera has its own thread that (re)opens it until it works, so one camera being off
(the arm is powered
down, the webcam is unplugged) does not affect the other, and it comes back without a
restart. Needs neither
the arm server nor the base server, sends no commands to the robot and changes no arm
camera settings.

Plain HTTP with only GET: nothing received from the network is deserialised. There is no
authentication:
anyone on the robot network can fetch images.
"""

import argparse
import json
import logging
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import cv2 as cv

DEFAULT_PORT = 8600
# As in prpl-tidybot: third_party/cameras.py (KinovaCamera) and third_party/constants.py
# (BASE_CAMERA_SERIAL).
WRIST_SOURCE = (
    "rtspsrc location=rtsp://192.168.1.10/color latency=0 ! decodebin ! videoconvert ! "
    "appsink sync=false max-buffers=1 drop=true"
)
BASE_SOURCE = "/dev/v4l/by-id/usb-046d_Logitech_Webcam_C930e_7DEAE8DE-video-index0"
MAX_AGE_S = 2.0  # an older frame is not served
RETRY_S = 2.0

_logger = logging.getLogger(__name__)


class LatestFrame:
    """Reads one camera in a background thread and keeps its newest frame."""

    def __init__(self, name: str, source: str) -> None:
        self.name, self.source = name, source
        self._latest: tuple[Any, float] | None = None
        threading.Thread(target=self._run, daemon=True).start()

    def _open(self) -> Any:
        if (
            " ! " in self.source
        ):  # a GStreamer pipeline (needs OpenCV built with GStreamer)
            return cv.VideoCapture(self.source, cv.CAP_GSTREAMER)
        cap = cv.VideoCapture(self.source)
        cap.set(cv.CAP_PROP_FOURCC, cv.VideoWriter.fourcc("M", "J", "P", "G"))
        cap.set(cv.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv.CAP_PROP_FRAME_HEIGHT, 360)
        cap.set(cv.CAP_PROP_BUFFERSIZE, 1)
        cap.set(cv.CAP_PROP_AUTOFOCUS, 0)
        cap.set(cv.CAP_PROP_FOCUS, 0)
        return cap

    def _run(self) -> None:
        working = None
        while True:
            cap = self._open()
            while cap.isOpened():
                ok, frame = cap.read()
                if not ok:
                    break
                self._latest = (frame, time.monotonic())
                if working is not True:
                    _logger.info("%s camera: receiving frames", self.name)
                    working = True
            cap.release()
            if working is not False:
                _logger.warning("%s camera: no frames; retrying", self.name)
                working = False
            time.sleep(RETRY_S)

    def age(self) -> float | None:
        """Seconds since the last frame, or None if there has been none."""
        latest = self._latest
        return None if latest is None else time.monotonic() - latest[1]

    def jpeg(self) -> bytes | None:
        """The newest frame as JPEG, or None if there is no fresh one."""
        latest = self._latest
        if latest is None or time.monotonic() - latest[1] > MAX_AGE_S:
            return None
        ok, data = cv.imencode(".jpg", latest[0], [cv.IMWRITE_JPEG_QUALITY, 90])
        return data.tobytes() if ok else None


def make_server(
    cameras: dict[str, LatestFrame], host: str, port: int
) -> ThreadingHTTPServer:
    """The HTTP server over `cameras` (name -> LatestFrame)."""

    class Handler(BaseHTTPRequestHandler):
        """GET only."""

        def do_GET(self) -> None:  # pylint: disable=invalid-name
            """Serve one camera's frame, or every camera's frame age."""
            name = self.path.strip("/")
            if not name:
                ages = {n: c.age() for n, c in cameras.items()}
                self._reply(200, "application/json", json.dumps(ages).encode())
            elif name not in cameras:
                self._reply(404, "text/plain", b"unknown camera")
            else:
                data = cameras[name].jpeg()
                if data is None:
                    self._reply(503, "text/plain", b"no fresh frame")
                else:
                    self._reply(200, "image/jpeg", data)

        def _reply(self, status: int, kind: str, body: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args: Any) -> None:  # one line per request is noise
            pass

    return ThreadingHTTPServer((host, port), Handler)


def cli() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="0.0.0.0", help="bind address")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--wrist-source", default=WRIST_SOURCE)
    parser.add_argument("--base-source", default=BASE_SOURCE)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    cameras = {
        "wrist": LatestFrame("wrist", args.wrist_source),
        "base": LatestFrame("base", args.base_source),
    }
    server = make_server(cameras, args.host, args.port)
    _logger.info("Serving camera frames on %s:%d", args.host, args.port)
    server.serve_forever()


if __name__ == "__main__":
    cli()
