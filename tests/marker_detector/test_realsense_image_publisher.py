"""Tests for marker_detector/realsense_image_publisher.py."""

import cv2 as cv
import numpy as np

from prpl_tidybot.marker_detector.realsense_image_publisher import (
    _encode_color_jpeg,
    _encode_depth_png,
)


def test_encode_color_jpeg_round_trips_shape():
    """A BGR frame encodes to JPEG and decodes back to the same shape."""
    frame = np.full((48, 64, 3), 100, dtype=np.uint8)
    encoded = _encode_color_jpeg(frame, jpeg_quality=70)
    assert encoded is not None
    decoded = cv.imdecode(np.frombuffer(encoded, dtype=np.uint8), cv.IMREAD_COLOR)
    assert decoded.shape == frame.shape


def test_encode_depth_png_is_lossless_uint16():
    """Depth survives PNG encoding exactly, including values above 255."""
    depth = np.arange(48 * 64, dtype=np.uint16).reshape(48, 64) * 3
    encoded = _encode_depth_png(depth)
    assert encoded is not None
    decoded = cv.imdecode(np.frombuffer(encoded, dtype=np.uint8), cv.IMREAD_UNCHANGED)
    assert decoded.dtype == np.uint16
    assert np.array_equal(decoded, depth)
