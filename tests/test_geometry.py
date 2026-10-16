"""Stage 0 — box geometry shared by detection (overlap suppression) and tracking (matching)."""

import pytest

from Treedetect.geometry import compute_iomin, compute_iou, get_centroid


def test_iou_known_values():
    assert compute_iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert compute_iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(50 / 150)
    assert compute_iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    assert compute_iou((0, 0, 0, 0), (0, 0, 0, 0)) == 0.0  # degenerate boxes do not divide by zero


def test_iou_ignores_corner_order():
    """Georeferenced tables carry ymin > ymax after the y flip; the helpers normalise corners."""
    assert compute_iou((0, 10, 10, 0), (0, 0, 10, 10)) == 1.0
    assert compute_iomin((10, 10, 0, 0), (2, 2, 4, 4)) == 1.0


def test_iomin_small_inside_large():
    assert compute_iomin((0, 0, 10, 10), (2, 2, 4, 4)) == 1.0  # fully contained -> 1 whatever the size ratio
    assert compute_iou((0, 0, 10, 10), (2, 2, 4, 4)) == pytest.approx(0.04)  # which plain IoU would miss


def test_centroid():
    assert get_centroid((0, 0, 10, 20)) == (5, 10)
