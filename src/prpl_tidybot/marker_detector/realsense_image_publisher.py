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

By default the stream is the highest resolution at which the device offers
both color and depth (see `choose_mode`): 1280x720 on the D455, at 30 fps on a
USB 3 port and 5 fps on USB 2. Anything calibrated against this camera (its
intrinsics, `third_person.json`) belongs to the size it was published at.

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


MAX_FPS = 30  # no point in streaming faster to the clients


def choose_mode(
    color_modes: set[tuple[int, int, int]], depth_modes: set[tuple[int, int, int]]
) -> tuple[int, int, int] | None:
    """The (width, height, fps) to stream: among the modes both the color and
    the depth stream offer, the largest frame, then the highest fps (up to
    `MAX_FPS`). `None` if they have none in common."""
    common = [m for m in color_modes & depth_modes if m[2] <= MAX_FPS]
    return max(common, key=lambda m: (m[0] * m[1], m[2])) if common else None


def _device_modes(
    rs: Any, serial: str | None
) -> tuple[set[tuple[int, int, int]], set[tuple[int, int, int]]]:
    """(width, height, fps) of the BGR color and 16-bit depth modes of the device."""
    color: set[tuple[int, int, int]] = set()
    depth: set[tuple[int, int, int]] = set()
    for device in rs.context().query_devices():
        if (
            serial is not None
            and device.get_info(rs.camera_info.serial_number) != serial
        ):
            continue
        for sensor in device.query_sensors():
            for profile in sensor.get_stream_profiles():
                if not profile.is_video_stream_profile():
                    continue
                video = profile.as_video_stream_profile()
                mode = (video.width(), video.height(), profile.fps())
                kind, fmt = profile.stream_type(), profile.format()
                if kind == rs.stream.color and fmt == rs.format.bgr8:
                    color.add(mode)
                elif kind == rs.stream.depth and fmt == rs.format.z16:
                    depth.add(mode)
        break
    return color, depth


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
        width: int | None = None,
        height: int | None = None,
        fps: int | None = None,
        jpeg_quality: int = 70,
        serial: str | None = None,
    ) -> None:
        super().__init__(hostname=hostname, port=port)
        # pylint: disable=import-outside-toplevel,import-error
        import pyrealsense2 as rs

        self._jpeg_quality = int(jpeg_quality)
        mode = choose_mode(*_device_modes(rs, serial)) or (
            REALSENSE_WIDTH,
            REALSENSE_HEIGHT,
            REALSENSE_FPS,
        )
        width, height, fps = (
            width or mode[0],
            height or mode[1],
            fps or mode[2],
        )
        self.mode = (width, height, fps)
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
