"""Subscriber for `RealSenseImagePublisher`.

Decodes the color JPEG into a BGR `ndarray` and the depth PNG into a float32
depth map in meters. Like `CeilingImageClient`, it caches the last successful
frames so brief publisher stalls return the most recent value instead of `None`.
"""

from multiprocessing.connection import Client, Connection

import cv2 as cv
import numpy as np

from prpl_tidybot.marker_detector.constants import REALSENSE_IMAGE_PORT
from prpl_tidybot.third_party.constants import CONN_AUTHKEY, SERVER_HOSTNAME


class RealSenseImageClient:
    """Subscriber for `RealSenseImagePublisher`: returns color and depth frames."""

    def __init__(
        self,
        host: str = SERVER_HOSTNAME,
        port: int = REALSENSE_IMAGE_PORT,
        poll_timeout_s: float = 1.0,
    ) -> None:
        self._conn: Connection = Client((host, port), authkey=CONN_AUTHKEY)
        self._poll_timeout_s = poll_timeout_s
        self._conn.send(None)
        self._last: tuple[np.ndarray | None, np.ndarray | None] = (None, None)

    def get_frames(self) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Return the latest `(color_bgr, depth_m)`; either is `None` if absent.

        `depth_m` is float32 meters aligned to the color frame, 0 where the
        sensor has no reading.
        """
        if self._conn.poll(timeout=self._poll_timeout_s):
            payload = self._conn.recv()
            self._conn.send(None)
            color, depth = self._last
            if payload.get("jpeg"):
                arr = np.frombuffer(payload["jpeg"], dtype=np.uint8)
                color = cv.imdecode(arr, cv.IMREAD_COLOR)
            if payload.get("depth_png"):
                arr = np.frombuffer(payload["depth_png"], dtype=np.uint8)
                raw = cv.imdecode(arr, cv.IMREAD_UNCHANGED)
                depth = raw.astype(np.float32) * payload["depth_scale"]
            self._last = (color, depth)
        return self._last

    def close(self) -> None:
        """Close the underlying connection."""
        self._conn.close()
