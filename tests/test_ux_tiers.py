"""Unit tests for Tier 1 & Tier 2 dashboard UX and calibration-automation helpers."""

from __future__ import annotations

import os
from types import SimpleNamespace

import numpy as np
import pytest

from soccer_analytics.analysis.presets import CameraFieldPreset, PresetLibrary, preset_slug
from soccer_analytics.analysis.reid import REID_FILE
from soccer_analytics.dashboard.match_state import match_artifact_health
from soccer_analytics.dashboard.pitch_clicks import (
    conditioning_hint,
    frame_outlier_summary,
    landmark_table,
)
from soccer_analytics.geometry.anchor_frames import select_line_scan_frames, suggest_anchor_frames
from soccer_analytics.geometry.gimbal_motion import PAN_MODEL_FILE
from soccer_analytics.geometry.pitch_calibration import PitchCalibration
from soccer_analytics.geometry.pitch_lines import detect_line_observations


def _fake_segment(n: int, *, ok: np.ndarray | None = None, fps: float = 15.0):
    return SimpleNamespace(
        time=np.arange(n, dtype=np.float64) / fps,
        ok=np.ones(n, dtype=bool) if ok is None else ok,
        meta={"fps": fps, "video": "dummy.mp4"},
    )


def _dummy_cal(
    residuals_m: tuple[float, ...] = (0.5, 0.5, 0.5, 0.5),
    *,
    ill_conditioned: bool = False,
    ambiguous: bool = False,
) -> PitchCalibration:
    return PitchCalibration(
        position=np.array([30.0, -10.0, 4.0]),
        base_rotation=np.eye(3),
        focal_scale=1.0,
        aspect=16 / 9,
        rms_error_m=float(np.sqrt(np.mean(np.square(residuals_m)))) if residuals_m else 0.0,
        residuals_m=residuals_m,
        excluded=(),
        ambiguous=ambiguous,
        ill_conditioned=ill_conditioned,
    )


# --- anchor_frames -------------------------------------------------------------------------------------------


def test_suggest_anchor_frames_prefers_wide_calm_frames():
    n = 300
    yaw = np.linspace(-60.0, 60.0, n)
    zoom = np.full(n, 40.0)
    # Give each heading region a wide, calm frame.
    for idx in (20, 150, 280):
        zoom[idx] = 4.0
    # Inject a zoomed-in spike right at the edges that should lose to the wide frames.
    zoom[0] = 70.0
    zoom[299] = 70.0
    # Mark frame 20 not-ok to ensure ok mask is respected.
    ok = np.ones(n, dtype=bool)
    ok[20] = False
    zoom[22] = 4.0

    anchors = suggest_anchor_frames(_fake_segment(n, ok=ok), {"yaw": yaw, "zoom": zoom})
    assert [a.slot for a in anchors] == ["left", "center", "right"]
    assert len({a.frame for a in anchors}) == 3
    by_slot = {a.slot: a for a in anchors}
    assert by_slot["left"].frame == 22
    assert by_slot["center"].frame == 150
    assert by_slot["right"].frame == 280
    assert all(a.zoom_factor == 4.0 for a in anchors)


def test_suggest_anchor_frames_fallback_without_log():
    anchors = suggest_anchor_frames(_fake_segment(100), None)
    assert len(anchors) == 3
    assert [a.slot for a in anchors] == ["left", "center", "right"]
    assert anchors[0].yaw_deg is None
    assert anchors[0].frame < anchors[1].frame < anchors[2].frame


def test_select_line_scan_frames_spreads_across_yaw_and_respects_window():
    n = 3000
    yaw = 60.0 * np.sin(np.linspace(0.0, 6.0 * np.pi, n))
    zoom = np.where((np.arange(n) % 20) == 0, 3.0, 35.0)
    frames = select_line_scan_frames(
        _fake_segment(n), {"yaw": yaw, "zoom": zoom}, target_count=20, min_spacing_frames=40, start_frame=100, end_frame=2800
    )
    assert len(frames) == 20
    assert frames == sorted(set(frames))
    assert all(100 <= f < 2800 for f in frames)
    # Every selected frame should prefer the wide zoom frames.
    assert np.mean(zoom[frames] <= 5.0) >= 0.8
    # Heading coverage should span most of [-60, +60].
    assert float(yaw[frames].min()) < -45.0
    assert float(yaw[frames].max()) > 45.0


def test_select_line_scan_frames_static_yaw_and_no_log():
    n = 500
    static = select_line_scan_frames(_fake_segment(n), {"yaw": np.zeros(n), "zoom": np.ones(n)}, target_count=10)
    assert len(static) == 10
    assert static == sorted(set(static))
    no_log = select_line_scan_frames(_fake_segment(n), None, target_count=10)
    assert len(no_log) == 10
    assert no_log[0] == 0 and no_log[-1] == n - 1


def test_detect_line_observations_accepts_explicit_frames(monkeypatch):
    seen: list[int] = []

    def fake_grab(_segment, frames, width=960):
        seen.extend(frames)
        return {}

    monkeypatch.setattr("soccer_analytics.geometry.pitch_lines._grab_sampled_frames", fake_grab)
    seg = _fake_segment(100)
    cal = _dummy_cal()
    q = np.broadcast_to(np.eye(3), (100, 3, 3)).copy()
    focal = np.full(100, 0.8)
    obs = detect_line_observations(
        seg, cal, q, focal, length_m=60.0, width_m=40.0, frames=[75, 5, 120, 5, 42]
    )
    assert obs == []
    assert seen == [5, 42, 75]


# --- presets -------------------------------------------------------------------------------------------------


def test_preset_library_round_trip(tmp_path):
    assert preset_slug("Home Field (9v9)!") == "home-field-9v9"
    lib = PresetLibrary(tmp_path)
    assert lib.list_presets() == []

    saved = CameraFieldPreset(
        name="Home Field 9v9",
        format="9v9",
        pitch_length_m=64.0,
        pitch_width_m=42.0,
        goal_width_m=7.32,
        camera_height_m=4.0,
        yaw_scale=0.9232,
        focal_scale=0.88,
    )
    lib.save(saved)
    loaded = lib.load("Home Field 9v9")
    assert loaded is not None
    assert loaded.format == "9v9"
    assert loaded.pitch_length_m == 64.0
    assert loaded.goal_width_m == 7.32
    assert loaded.yaw_scale == pytest.approx(0.9232)
    assert [p.name for p in lib.list_presets()] == ["Home Field 9v9"]

    # Corrupt file is ignored cleanly.
    (tmp_path / "broken.json").write_text("{not json")
    assert [p.name for p in lib.list_presets()] == ["Home Field 9v9"]

    assert lib.delete("Home Field 9v9") is True
    assert lib.load("Home Field 9v9") is None


# --- frame_outlier_summary & conditioning_hint ---------------------------------------------------------------


def test_frame_outlier_summary_flags_whole_bad_frame_only():
    clicks = [
        {"frame": 100, "label": "a"},
        {"frame": 100, "label": "b"},
        {"frame": 100, "label": "c"},
        {"frame": 100, "label": "d"},
        {"frame": 10108, "label": "a"},
        {"frame": 10108, "label": "b"},
        {"frame": 10108, "label": "c"},
        {"frame": 10108, "label": "d"},
    ]
    # Frame 100 has 1 bad click (25%), frame 10108 has 4/4 bad clicks (100%).
    cal = _dummy_cal((0.4, 0.6, 0.5, 14.0, 22.0, 18.0, 31.0, 25.0))
    flagged = frame_outlier_summary(cal, clicks, threshold_m=10.0)
    assert len(flagged) == 1
    assert flagged[0].frame == 10108
    assert flagged[0].click_count == 4
    assert flagged[0].bad_count == 4
    assert flagged[0].median_error_m == pytest.approx(23.5)
    assert flagged[0].indices == (4, 5, 6, 7)


def test_conditioning_hint_messages():
    table = landmark_table(60.0, 40.0, format_name="9v9")
    # Fewer than 4 clicks.
    msg = conditioning_hint(None, [({"frame": 0}, "corner near-left"), ({"frame": 0}, "corner far-left")], table, pitch_length_m=60.0, pitch_width_m=40.0)
    assert msg is not None and "2 more" in msg

    # Clustered on far end only + ill-conditioned.
    far_cluster = [
        ({"frame": 0}, "corner far-right"),
        ({"frame": 0}, "goal post right-far"),
        ({"frame": 0}, "goal post right-near"),
        ({"frame": 0}, "penalty spot right"),
    ]
    hint = conditioning_hint(
        _dummy_cal(ill_conditioned=True), far_cluster, table, pitch_length_m=60.0, pitch_width_m=40.0
    )
    assert hint is not None
    assert "poorly constrained" in hint
    assert "near-side" in hint

    # Collinear clicks along one touchline.
    collinear = [
        ({"frame": 0}, "corner near-left"),
        ({"frame": 0}, "halfway near"),
        ({"frame": 0}, "corner near-right"),
        ({"frame": 100}, "halfway near"),
    ]
    col_hint = conditioning_hint(
        _dummy_cal(ill_conditioned=True), collinear, table, pitch_length_m=60.0, pitch_width_m=40.0
    )
    assert col_hint is not None and "one line" in col_hint


# --- match_artifact_health -----------------------------------------------------------------------------------


def _touch(path, ts: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{}")
    os.utime(path, (ts, ts))


def test_match_artifact_health_states(tmp_path):
    mdir = tmp_path / "match"
    sdir = tmp_path / "seg"
    mdir.mkdir()
    sdir.mkdir()

    # Empty match: everything missing (except pan axis na when has_log=False).
    empty = {item.key: item.state for item in match_artifact_health(mdir, sdir, has_log=False)}
    assert empty == {
        "cal": "missing",
        "pan": "na",
        "reid": "missing",
        "report": "missing",
        "jerseys": "missing",
        "events": "missing",
    }

    # Build a clean timeline where everything is fresh.
    _touch(sdir / "meta.json", 100.0)
    _touch(mdir / "clicks.json", 105.0)
    _touch(sdir / PAN_MODEL_FILE, 110.0)
    _touch(mdir / "calibration.json", 111.0)  # within 2s grace
    _touch(sdir / REID_FILE, 120.0)
    _touch(mdir / "jerseys.json", 125.0)
    _touch(mdir / "report.json", 130.0)
    _touch(mdir / "events.json", 135.0)

    fresh = {item.key: item.state for item in match_artifact_health(mdir, sdir, has_log=True)}
    assert all(state == "ok" for state in fresh.values()), fresh

    # Update calibration later -> report, jerseys, and events become stale; pose_source mismatch marks cal stale.
    _touch(mdir / "calibration.json", 200.0)
    stale = {
        item.key: item.state
        for item in match_artifact_health(mdir, sdir, has_log=True, pose_source_mismatch=True)
    }
    assert stale["cal"] == "stale"
    assert stale["report"] == "stale"
    assert stale["jerseys"] == "stale"
    assert stale["events"] == "stale"
    assert stale["reid"] == "ok"


# --- cross-linked segment guards -----------------------------------------------------------------------------


def test_saved_segment_and_add_segment_ignore_foreign_match_segments(tmp_path):
    import json
    from soccer_analytics.analysis.library import MatchLibrary, MatchRecord
    from soccer_analytics.dashboard.match_state import _saved_segment

    # Create two matches under a shared analysis/ root.
    m1_dir = tmp_path / "analysis" / "match_a"
    m2_dir = tmp_path / "analysis" / "match_b"
    s1 = m1_dir / "segments" / "seg_a"
    s2 = m2_dir / "segments" / "seg_b"
    for s, start, end in ((s1, 10.0, 100.0), (s2, 200.0, 500.0)):
        s.mkdir(parents=True)
        (s / "meta.json").write_text(json.dumps({"start_s": start, "end_s": end}))

    lib = MatchLibrary(tmp_path / "analysis")
    rec_a = MatchRecord(
        match_id="match_a",
        sources=["a.mp4"],
        segments=[str(s1), str(s2)],  # simulate stale cross-link to match_b
    )
    lib.save(rec_a, m1_dir)

    # _saved_segment must prefer match_a's own segment over the cross-linked match_b segment.
    chosen_path, window = _saved_segment(m1_dir, lib.load("match_a"))
    assert chosen_path == str(s1)
    assert window == (10.0, 100.0)

    # add_segment must deduplicate resolved paths and reject segments inside another match's analysis dir.
    lib.add_segment("match_a", str(s1))
    lib.add_segment("match_a", str(s2))
    assert len(lib.load("match_a").segments) == 2  # existing untouched; no new duplicate or second cross-link
    rec_b = MatchRecord(match_id="match_b", sources=["b.mp4"], segments=[])
    lib.save(rec_b, m2_dir)
    lib.add_segment("match_b", str(s1))
    assert lib.load("match_b").segments == []
    lib.add_segment("match_b", str(s2))
    lib.add_segment("match_b", str(s2))
    assert len(lib.load("match_b").segments) == 1


# --- camera_fov_polygons -------------------------------------------------------------------------------------


def test_camera_fov_polygons_narrows_with_zoom_and_clamps_horizon():
    from soccer_analytics.geometry.pitch_calibration import camera_fov_polygons

    # Camera at (50, -5, 4) looking +Y (across pitch) tilted down ~15 degrees.
    # Camera frame: +x -> +X (right), +y -> -Z (down), +z -> +Y (forward).
    tilt = np.radians(15.0)
    r_cam_to_world = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, -np.sin(tilt), np.cos(tilt)],
            [0.0, -np.cos(tilt), -np.sin(tilt)],
        ],
        dtype=np.float64,
    )
    cal = PitchCalibration(
        position=np.array([50.0, -5.0, 4.0]),
        base_rotation=r_cam_to_world,
        focal_scale=1.0,
        aspect=9 / 16,
        rms_error_m=0.3,
        residuals_m=(0.3, 0.3, 0.3, 0.3),
    )
    q = np.broadcast_to(np.eye(3), (4, 3, 3)).copy()
    # Frame 0..1 wide (f=0.7), frame 2..3 zoomed in (f=1.4).
    focal = np.array([0.7, 0.7, 1.4, 1.4], dtype=np.float64)
    polys, step = camera_fov_polygons(cal, q, focal, pitch_length_m=100.0, pitch_width_m=64.0, stride=2)
    assert step == 2
    assert polys.shape == (2, 4, 2)
    assert np.isfinite(polys).all()
    # Both BL and BR sit symmetrically across x=50 and in front of the camera (y > -5).
    wide_bl, wide_br, wide_tr, wide_tl = polys[0]
    zoom_bl, zoom_br, zoom_tr, zoom_tl = polys[1]
    assert wide_bl[0] < 50.0 < wide_br[0]
    assert wide_bl[1] > -5.0 and wide_br[1] > -5.0
    # Zooming in narrows the ground footprint horizontally (BR_x - BL_x and TR_x - TL_x).
    assert (zoom_br[0] - zoom_bl[0]) < (wide_br[0] - wide_bl[0])
    assert (zoom_tr[0] - zoom_tl[0]) < (wide_tr[0] - wide_tl[0])
