"""Color + depth publisher for an Intel RealSense D455.

Same transport as `CeilingImagePublisher`: it runs in-process inside the
marker-detector daemon and serves encoded frames over the multiprocessing-
connection protocol, so off-host clients (see `RealSenseImageClient`) can read
them over TCP. Unlike the ceiling cameras, nothing in-process consumes these
frames, so the publisher drives the `pyrealsense2` pipeline directly instead of
going through a shared-memory `CameraServer`.

The published payload is `{"jpeg": <bytes>, "depth_png": <bytes>,
"depth_scale": <float>}`. `jpeg` is the BGR color frame, so a plain
`CeilingImageClient` can read it too. `depth_png` is a lossless 16-bit PNG of
the depth frame aligned to the color frame; multiply by `depth_scale` for
meters (0 means no depth).

`pyrealsense2` is imported lazily, so hosts without the SDK can still run the
marker detector.
"""

from typing import Any

import cv2 as cv
import numpy as np

from prpl_tidybot.marker_detector.constants import (
    REALSENSE_FPS,
    REALSENSE_HEIGHT,
    REALSENSE_IMAGE_PORT,
    REALSENSE_WIDTH,
)
from prpl_tidybot.marker_detector.publisher import Publisher


def _encode_color_jpeg(color: np.ndarray, jpeg_quality: int) -> bytes | None:
    """JPEG-encode a BGR frame; `None` if encoding failed."""
    success, jpeg = cv.imencode(
        ".jpg", color, [int(cv.IMWRITE_JPEG_QUALITY), jpeg_quality]
    )
    return jpeg.tobytes() if success else None


def _encode_depth_png(depth: np.ndarray) -> bytes | None:
    """Losslessly encode a uint16 depth frame; `None` if encoding failed.

    Compression level 1 keeps the encode cheap; depth maps compress well anyway.
    """
    success, png = cv.imencode(".png", depth, [int(cv.IMWRITE_PNG_COMPRESSION), 1])
    return png.tobytes() if success else None


class RealSenseImagePublisher(Publisher):
    """Publishes JPEG color and 16-bit PNG depth frames from a RealSense."""

    def __init__(
        self,
        hostname: str = "localhost",
        port: int = REALSENSE_IMAGE_PORT,
        width: int = REALSENSE_WIDTH,
        height: int = REALSENSE_HEIGHT,
        fps: int = REALSENSE_FPS,
        jpeg_quality: int = 70,
        serial: str | None = None,
    ) -> None:
        super().__init__(hostname=hostname, port=port)
        # pylint: disable=import-outside-toplevel,import-error
        import pyrealsense2 as rs

        self._jpeg_quality = int(jpeg_quality)
        config = rs.config()
        if serial is not None:
            config.enable_device(serial)
        config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
        config.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
        self._pipeline = rs.pipeline()
        profile = self._pipeline.start(config)
        self._depth_scale = float(
            profile.get_device().first_depth_sensor().get_depth_scale()
        )
        # Resample depth into the color camera's frame so pixels correspond.
        self._align = rs.align(rs.stream.color)

    def get_data(self) -> dict[str, Any]:
        frames = self._align.process(self._pipeline.wait_for_frames())
        color = np.asanyarray(frames.get_color_frame().get_data())
        depth = np.asanyarray(frames.get_depth_frame().get_data())
        return {
            "jpeg": _encode_color_jpeg(color, self._jpeg_quality),
            "depth_png": _encode_depth_png(depth),
            "depth_scale": self._depth_scale,
        }

    def clean_up(self) -> None:
        self._pipeline.stop()
