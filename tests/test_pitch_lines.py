"""Tests for format-aware straight pitch marking segments used by line observation detection."""

from __future__ import annotations

import pytest

from soccer_analytics.geometry.pitch_lines import pitch_marking_lines
from soccer_analytics.geometry.pitch_markings import ELEVEN_A_SIDE, NINE_A_SIDE, SEVEN_A_SIDE


def _y_values(segments: list[tuple[tuple[float, float], tuple[float, float]]]) -> list[float]:
    return [pt[1] for seg in segments for pt in seg]


def _x_values(segments: list[tuple[tuple[float, float], tuple[float, float]]]) -> list[float]:
    return [pt[0] for seg in segments for pt in seg]


def test_11v11_64m_matches_standard_boxes_centered_on_half_width() -> None:
    segments = pitch_marking_lines(100.0, 64.0, format_name="11v11")
    # 3 outer/halfway + 2 * (1 goal line + 3 penalty box + 3 goal box) = 17
    assert len(segments) == 17
    ys = _y_values(segments)
    xs = _x_values(segments)
    assert pytest.approx(32.0 - ELEVEN_A_SIDE.penalty_area_half_width_m) in ys
    assert pytest.approx(32.0 + ELEVEN_A_SIDE.penalty_area_half_width_m) in ys
    assert pytest.approx(32.0 - ELEVEN_A_SIDE.goal_area_half_width_m) in ys
    assert pytest.approx(ELEVEN_A_SIDE.penalty_area_depth_m) in xs
    assert pytest.approx(100.0 - ELEVEN_A_SIDE.penalty_area_depth_m) in xs


def test_non_64m_width_centers_boxes_on_actual_half_width() -> None:
    segments = pitch_marking_lines(105.0, 68.0, format_name="11v11")
    ys = _y_values(segments)
    # Must center on 34.0, not hardcoded 32.0
    assert pytest.approx(34.0 - ELEVEN_A_SIDE.penalty_area_half_width_m) in ys
    assert pytest.approx(34.0 + ELEVEN_A_SIDE.penalty_area_half_width_m) in ys
    assert all(abs(y - (32.0 - ELEVEN_A_SIDE.penalty_area_half_width_m)) > 1.0 for y in ys)


def test_9v9_uses_9v9_box_dimensions_centered_on_pitch() -> None:
    segments = pitch_marking_lines(60.0, 40.0, format_name="9v9")
    assert len(segments) == 17
    xs = _x_values(segments)
    ys = _y_values(segments)
    assert pytest.approx(NINE_A_SIDE.penalty_area_depth_m) in xs
    assert pytest.approx(60.0 - NINE_A_SIDE.penalty_area_depth_m) in xs
    assert pytest.approx(20.0 - NINE_A_SIDE.penalty_area_half_width_m) in ys
    assert pytest.approx(20.0 + NINE_A_SIDE.penalty_area_half_width_m) in ys
    assert pytest.approx(20.0 - NINE_A_SIDE.goal_area_half_width_m) in ys


def test_7v7_omits_goal_area_segments() -> None:
    segments = pitch_marking_lines(50.0, 30.0, format_name="7v7")
    # 3 outer/halfway + 2 * (1 goal line + 3 penalty box) = 11 (no goal box)
    assert len(segments) == 11
    xs = _x_values(segments)
    ys = _y_values(segments)
    assert pytest.approx(SEVEN_A_SIDE.penalty_area_depth_m) in xs
    assert pytest.approx(15.0 - SEVEN_A_SIDE.penalty_area_half_width_m) in ys
    assert pytest.approx(15.0 + SEVEN_A_SIDE.penalty_area_half_width_m) in ys


def test_scan_for_line_reports_perpendicular_normal_not_tangent() -> None:
    import numpy as np

    from soccer_analytics.geometry.pitch_lines import _scan_for_line

    # Horizontal white line shifted down by 2 px from predicted y = 100 on a 640x360 image (within MAX_PERP_ERROR)
    img = np.full((360, 640, 3), 60, dtype=np.uint8)
    img[101:104, 100:540] = 220
    pa = np.array([120.0 / 640.0, 100.0 / 640.0])
    pb = np.array([520.0 / 640.0, 100.0 / 640.0])
    obs = _scan_for_line(img, frame=0, a=(0.0, 0.0), b=(10.0, 0.0), pa=pa, pb=pb, seg_index=0)
    assert obs is not None
    # Horizontal line tangent is (1, 0), so the constraint normal MUST be (0, ±1), not (±1, 0)
    assert abs(obs.direction[0]) < 1e-6
    assert abs(abs(obs.direction[1]) - 1.0) < 1e-6
    assert obs.v * 640.0 == pytest.approx(102.0, abs=1.5)
