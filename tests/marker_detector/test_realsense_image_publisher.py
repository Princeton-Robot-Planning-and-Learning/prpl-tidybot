"""Tests for marker_detector/realsense_image_publisher.py."""

import cv2 as cv
import numpy as np

from prpl_tidybot.marker_detector.realsense_image_publisher import (
    choose_mode,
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


def test_choose_mode_usb2_is_the_largest_common_frame_at_its_best_fps():
    """On USB 2 color and depth only share 1280x720 at 5 fps (and 640x480)."""
    color = {(1280, 800, 8), (1280, 720, 5), (1280, 720, 15), (640, 480, 30)}
    depth = {(1280, 720, 5), (640, 480, 5), (640, 480, 30)}
    assert choose_mode(color, depth) == (1280, 720, 5)


def test_choose_mode_usb3_streams_1280x720_at_30():
    """With USB 3 the same frame is offered at 30 fps."""
    modes = {(1280, 720, 5), (1280, 720, 30), (640, 480, 60)}
    assert choose_mode(modes, modes) == (1280, 720, 30)


def test_choose_mode_without_common_mode_is_none():
    """No shared mode: the caller falls back to its constants."""
    assert choose_mode({(1280, 800, 8)}, {(640, 480, 30)}) is None
    assert choose_mode(set(), set()) is None
