"""Tests for OSNet ReID storage, crop selection, and ReID-assisted Stage B stitching."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from soccer_analytics.analysis.projection import PitchDetections
from soccer_analytics.analysis.reid import (
    EMBEDDING_DIM,
    ReIDStore,
    _build_osnet_x1_0,
    load_reid_sidecar,
    prototype_distance,
    save_reid_sidecar,
)
from soccer_analytics.analysis.stage_b import (
    _stitch_tracks,
    _track_people,
)

EXTRACT_REID_PATH = Path(__file__).resolve().parents[1] / "scripts" / "extract_reid.py"
_spec = importlib.util.spec_from_file_location("extract_reid", EXTRACT_REID_PATH)
extract_reid = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(extract_reid)


def _unit(seed: int, dim: int = 8) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.normal(size=dim).astype(np.float32)
    return v / np.linalg.norm(v)


def _ortho_pair(dim: int = 8) -> tuple[np.ndarray, np.ndarray]:
    a = np.zeros(dim, dtype=np.float32)
    b = np.zeros(dim, dtype=np.float32)
    a[0] = 1.0
    b[1] = 1.0
    return a, b


def _detections(rows: list[tuple[int, float, float, list[float], int]]) -> PitchDetections:
    n = len(rows)
    frame = np.array([r[0] for r in rows], dtype=np.int32)
    xy = np.array([[r[1], r[2]] for r in rows], dtype=np.float64)
    kit = np.array([r[3] for r in rows], dtype=np.float64)
    det_index = np.array([r[4] for r in rows], dtype=np.int32)
    return PitchDetections(
        frame=frame,
        time=frame / 5.0,
        xy=xy,
        sigma_m=np.full(n, 0.3),
        valid=np.ones(n, dtype=bool),
        height_px=np.full(n, 100.0),
        box=np.full((n, 4), 0.25),
        conf=np.full(n, 0.9),
        kit=kit,
        det_track=np.full(n, -1, dtype=np.int32),
        det_index=det_index,
        aim_xy=np.full((int(frame.max()) + 1, 2), np.nan),
        camera_xy=np.zeros(2),
    )


def _chain(x0: float, kit: list[float], frames: range, base_idx: int, step: float = 0.2):
    return [(f, x0 + step * i, 10.0, kit, base_idx + i) for i, f in enumerate(frames)]


KIT_SAME = [0.5, 1.0, 0.0, 0.0, 0.2, 0.9]
KIT_NONE = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]


def test_reid_sidecar_round_trip_and_stale_check(tmp_path):
    v0, v1 = _ortho_pair(16)
    save_reid_sidecar(
        tmp_path,
        det_row=np.array([20, 5], dtype=np.int32),
        det_frame=np.array([2, 0], dtype=np.int32),
        emb=np.stack([v1, v0]),
        meta={"model": "test", "num_detections": 100},
    )
    loaded = load_reid_sidecar(tmp_path, expected_detections=100)
    assert loaded is not None
    assert len(loaded) == 2
    assert list(loaded.det_row) == [5, 20]
    p = loaded.prototype_for_det_rows(np.array([5, 999]))
    assert p is not None and prototype_distance(p, v0) < 1e-4
    assert loaded.prototype_for_det_rows(np.array([123, 456])) is None
    assert load_reid_sidecar(tmp_path, expected_detections=99) is None


def test_select_reid_crops_spreads_across_track_and_skips_short_tracks():
    # Track 1: 10 frames (eligible), Track 2: 2 frames (below min_obs=4), Track 3: tiny boxes
    frames = np.array(list(range(10)) + [0, 1] + [0, 1, 2, 3, 4], dtype=np.int32)
    tracks = np.array([1] * 10 + [2] * 2 + [3] * 5, dtype=np.int32)
    boxes = np.zeros((len(frames), 4), dtype=np.float32)
    boxes[:12, 3] = 0.05  # 96 px at 1920
    boxes[12:, 3] = 0.01  # 19 px at 1920 (too small)
    confs = np.full(len(frames), 0.9, dtype=np.float32)

    plan = extract_reid.select_reid_crops(frames, boxes, confs, tracks, min_obs=4, max_per_track=4)
    chosen_rows = [row for items in plan.values() for row, _box in items]
    assert len(chosen_rows) == 4
    assert all(tracks[r] == 1 for r in chosen_rows)


def test_reid_vetoes_same_kit_mismatch_inside_short_gap():
    v_a, v_b = _ortho_pair(8)
    rows = _chain(10.0, KIT_SAME, range(0, 8), base_idx=100) + _chain(12.0, KIT_SAME, range(24, 32), base_idx=200)
    dets = _detections(rows)
    assignment = _track_people(dets, np.ones(len(rows), dtype=bool))
    assert len(assignment.tracks) == 2

    reid = ReIDStore(det_row=np.array([102, 202]), emb=np.stack([v_a, v_b]), meta={})
    stitched_reid = _stitch_tracks(dets, assignment, reid=reid)
    assert len(stitched_reid.tracks) == 2, "orthogonal ReID prototypes must veto same-kit join"

    # Without ReID, identical kits within the sprint window do stitch.
    stitched_no_reid = _stitch_tracks(dets, assignment, reid=None)
    assert len(stitched_no_reid.tracks) == 1


def test_reid_breaks_same_kit_tie_by_appearance_not_just_distance():
    v_a, v_b = _ortho_pair(8)
    # Two teammates end at x=11.4 and x=12.4; a continuation appears at x=12.2 (closer to B, same ReID as A).
    rows = (
        _chain(10.0, KIT_SAME, range(0, 8), base_idx=100)  # A -> ends x=11.4
        + _chain(11.0, KIT_SAME, range(0, 8), base_idx=200)  # B -> ends x=12.4
        + _chain(12.2, KIT_SAME, range(24, 32), base_idx=300)  # C -> matches A by ReID
    )
    dets = _detections(rows)
    assignment = _track_people(dets, np.ones(len(rows), dtype=bool))
    assert len(assignment.tracks) == 3

    reid = ReIDStore(
        det_row=np.array([102, 202, 302]),
        emb=np.stack([v_a, v_b, v_a]),
        meta={},
    )
    stitched = _stitch_tracks(dets, assignment, reid=reid)
    assert len(stitched.tracks) == 2
    by_len = sorted(stitched.tracks.values(), key=len)
    assert len(by_len[0]) == 8
    assert len(by_len[1]) == 16
    assert set(dets.det_index[by_len[1]]) >= {100, 300}


def test_reid_second_pass_links_long_gap_only_when_high_confidence():
    v_a, v_b = _ortho_pair(8)
    # Gap = 50 frames = 10 s at 5 fps (beyond normal 6 s stitch limit, inside 12 s long-gap pass)
    rows = (
        _chain(10.0, KIT_NONE, range(0, 8), base_idx=100)
        + _chain(14.0, KIT_NONE, range(58, 66), base_idx=200)
    )
    dets = _detections(rows)
    assignment = _track_people(dets, np.ones(len(rows), dtype=bool))
    assert len(assignment.tracks) == 2

    assert len(_stitch_tracks(dets, assignment, reid=None).tracks) == 2

    # Cosine sim 0.82 (< 0.88 long-gap gate) must NOT link across 10 s.
    v_weak = (0.82 * v_a + np.sqrt(1.0 - 0.82**2) * v_b).astype(np.float32)
    reid_weak = ReIDStore(det_row=np.array([102, 202]), emb=np.stack([v_a, v_weak]), meta={})
    assert len(_stitch_tracks(dets, assignment, reid=reid_weak).tracks) == 2

    # Strong match (sim 0.95 >= 0.88) links across 10 s even with no kit color.
    v_strong = (0.95 * v_a + np.sqrt(1.0 - 0.95**2) * v_b).astype(np.float32)
    reid_strong = ReIDStore(det_row=np.array([102, 202]), emb=np.stack([v_a, v_strong]), meta={})
    stitched = _stitch_tracks(dets, assignment, reid=reid_strong)
    assert len(stitched.tracks) == 1


def test_reid_second_pass_respects_long_gap_distance_cap():
    v_a, _ = _ortho_pair(8)
    # 10 s gap, 28 m jump (> STITCH_LONG_MAX_DISTANCE_M = 18 m, even though sprint envelope is 72 m)
    rows = (
        _chain(10.0, KIT_NONE, range(0, 8), base_idx=100)
        + _chain(38.0, KIT_NONE, range(58, 66), base_idx=200)
    )
    dets = _detections(rows)
    assignment = _track_people(dets, np.ones(len(rows), dtype=bool))
    reid = ReIDStore(det_row=np.array([102, 202]), emb=np.stack([v_a, v_a]), meta={})
    assert len(_stitch_tracks(dets, assignment, reid=reid).tracks) == 2


@pytest.mark.parametrize("weights_name", ["osnet_x1_0_sportsmot.safetensors"])
def test_osnet_architecture_forward_shape(weights_name):
    torch = pytest.importorskip("torch")
    net = _build_osnet_x1_0().eval()
    x = torch.zeros(2, 3, 256, 128)
    with torch.no_grad():
        y = net(x)
    assert y.shape == (2, EMBEDDING_DIM)
    weights = Path(__file__).resolve().parents[1] / "data" / "models" / "reid" / weights_name
    if weights.exists():
        from safetensors.torch import load_file

        state = {k: v for k, v in load_file(str(weights)).items() if not k.startswith("classifier.")}
        missing, unexpected = net.load_state_dict(state, strict=False)
        assert not missing and not unexpected


def test_online_tracker_vetoes_cross_botsort_reid_mismatch():
    v_a, v_b = _ortho_pair(8)
    # BoT-SORT track 1 ends at frame 3; BoT-SORT track 2 starts 1 frame later at the exact same spot.
    rows = _chain(10.0, KIT_SAME, range(0, 4), base_idx=100) + _chain(10.8, KIT_SAME, range(5, 9), base_idx=200)
    dets = _detections(rows)
    dets.det_track[:4] = 1
    dets.det_track[4:] = 2
    keep = np.ones(len(rows), dtype=bool)

    reid = ReIDStore(det_row=np.array([100, 200]), emb=np.stack([v_a, v_b]), meta={})
    # Without ReID, the online tracker merges BoT-SORT 1 and 2 purely by position + same kit.
    assert len(_track_people(dets, keep, reid=None).tracks) == 1
    # With ReID, orthogonal prototypes veto the cross-BoT-SORT swap immediately.
    assert len(_track_people(dets, keep, reid=reid).tracks) == 2


def test_wildcard_unembedded_fragment_cannot_bridge_mismatched_reid_tracks():
    from soccer_analytics.analysis.stage_b import _merge_chains, TrackAssignment

    v_a, v_b = _ortho_pair(8)
    # Chain: 0 (v_a) -> 1 (no ReID) -> 2 (v_b). Pairwise links pass, but _merge_chains must cut at 2.
    tracks = {
        0: np.array([0, 1]),
        1: np.array([2]),
        2: np.array([3, 4]),
    }
    track_id = np.array([0, 0, 1, 2, 2], dtype=np.int32)
    successor = {0: 1, 1: 2}
    merged = _merge_chains(
        tracks,
        successor,
        track_id,
        {},
        {},
        protos_head={0: v_a, 1: None, 2: v_b},
        protos_tail={0: v_a, 1: None, 2: v_b},
        max_reid_dist=0.22,
    )
    assert len(merged.tracks) == 2
    sizes = sorted(len(v) for v in merged.tracks.values())
    assert sizes == [2, 3]
    assert set(merged.tracks[2]) == {3, 4}
    assert (merged.track_id[[3, 4]] == 2).all()


def test_wildcard_unembedded_fragment_still_bridges_matching_reid_tracks():
    from soccer_analytics.analysis.stage_b import _merge_chains

    v_a, _ = _ortho_pair(8)
    tracks = {0: np.array([0, 1]), 1: np.array([2]), 2: np.array([3, 4])}
    track_id = np.array([0, 0, 1, 2, 2], dtype=np.int32)
    merged = _merge_chains(
        tracks,
        {0: 1, 1: 2},
        track_id,
        {},
        {},
        protos_head={0: v_a, 1: None, 2: v_a},
        protos_tail={0: v_a, 1: None, 2: v_a},
        max_reid_dist=0.22,
    )
    assert len(merged.tracks) == 1
    assert len(merged.tracks[0]) == 5
