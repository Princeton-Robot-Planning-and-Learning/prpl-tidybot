"""Tests for marker_detector/server.py."""

import math

import numpy as np

from prpl_tidybot.marker_detector.constants import (
    DETECTED_MARKER_IDS,
    MARKER_IDS,
    MARKER_PARAMS,
    ROBOT_DIAG,
)
from prpl_tidybot.marker_detector.server import (
    Detector,
    _get_angle_offsets,
    _merge_target_estimates,
)


def test_merge_targets_seen_by_both_cameras_are_averaged():
    """Both cameras see marker 23: the estimates average, residual = distance."""
    targets, residuals = _merge_target_estimates([{23: (1.0, 2.0)}, {23: (1.0, 2.1)}])
    assert targets == {23: (1.0, 2.05)}
    assert np.isclose(residuals[23], 0.1)


def test_merge_target_seen_by_one_camera_passes_through():
    """A marker seen by a single camera is unchanged and has no residual."""
    targets, residuals = _merge_target_estimates([{23: (1.0, 2.0)}, {}])
    assert targets == {23: (1.0, 2.0)}
    assert not residuals


def test_merge_disjoint_targets_across_cameras():
    """Cameras seeing different markers each contribute their own estimate."""
    targets, residuals = _merge_target_estimates([{23: (1.0, 2.0)}, {24: (-1.0, 0.5)}])
    assert targets == {23: (1.0, 2.0), 24: (-1.0, 0.5)}
    assert not residuals


def test_merge_no_targets():
    """No detections at all yields empty targets and residuals."""
    assert _merge_target_estimates([{}, {}]) == ({}, {})
    assert _merge_target_estimates([]) == ({}, {})


class _IdentityProjector:
    """Pixels are already map-frame metres."""

    def project_to_heights(self, pixels, heights):  # pylint: disable=unused-argument
        return pixels


def _detector(inverse_heading):
    # pylint: disable=protected-access
    detector = Detector.__new__(Detector)
    detector.projector = _IdentityProjector()
    detector.angle_offsets = _get_angle_offsets()
    detector.position_offset = ROBOT_DIAG / 2 - MARKER_PARAMS[
        "sticker_length"
    ] / math.sqrt(2)
    detector.inverse_heading = inverse_heading
    detector._slot_to_aruco_id = np.array(DETECTED_MARKER_IDS, dtype=np.int32)
    detector._num_robot_slots = len(MARKER_IDS)
    return detector


def _markers(centers_by_slot):
    half = MARKER_PARAMS["marker_length"] / 2
    square = np.array([[-half, half], [half, half], [half, -half], [-half, -half]])
    corners = tuple(
        np.array([c + square], dtype=np.float32) for c in centers_by_slot.values()
    )
    indices = np.array(list(centers_by_slot), dtype=np.int32).reshape(-1, 1)
    return corners, indices


def test_robot_heading_pair_headings_straddling_pi_are_averaged_circularly():
    """Three stickers whose pair headings are -3.139, -3.142 and +3.139 (the
    robot faces 0 with the heading flipped by pi) gave a plain-mean heading of
    -1.05 rad and a pose 0.14 m off. The circular mean gives the true pose."""
    centers = {
        0: np.array([0.366, -0.789]),
        1: np.array([0.015, -0.790]),
        2: np.array([0.016, -0.439]),
    }
    pose = _detector(True).get_poses_from_markers(*_markers(centers))["poses"][0]
    assert abs(pose[0] - 0.191) < 0.01 and abs(pose[1] + 0.614) < 0.01
    assert abs(pose[2]) < 0.05
