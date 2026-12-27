"""Select representative anchor frames and white-line scan frames from gimbal telemetry.

Setting up pitch homography works best when the clicked landmarks sit in sharp, widest-angle (``1.0x`` zoom),
stationary frames spanning the camera's full pan range. Picking those by scrubbing a 40-minute timeline wastes
time and tends to land on motion-blurred pans or zoomed-in shots that hide most of the markings.

The same selection problem applies to ``scripts/fit_pan_axis.py --detect-lines``: a uniform frame stride wastes
decode and solve budget on repeated headings and zoomed-in closeups, whereas binning across yaw picks ~30 crisp
views covering the entire tripod sweep.

Everything here is pure numpy and degrades gracefully when a segment has no gimbal log.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Pan rate above this (degrees per analysis frame) introduces noticeable motion blur and gimbal lag.
DEFAULT_MAX_PAN_DEG_PER_FRAME = 0.35
# When a frame is within this fraction of the segment's minimum zoom factor, treat it as widest-FOV.
WIDE_ZOOM_TOLERANCE = 0.05


@dataclass(frozen=True)
class AnchorFrame:
    """One recommended calibration anchor frame from the segment."""

    slot: str  # "left", "center", or "right"
    label: str  # user-facing label, e.g. "Left"
    frame: int
    time_s: float
    yaw_deg: float | None
    zoom_factor: float | None  # raw gimbal zoom step (lower = wider FOV)
    pan_rate_deg_per_frame: float


def _ok_mask(segment, frame_count: int) -> np.ndarray:
    ok = getattr(segment, "ok", None)
    if ok is None or len(ok) != frame_count:
        return np.ones(frame_count, dtype=bool)
    return np.asarray(ok, dtype=bool)


def _time_array(segment, frame_count: int) -> np.ndarray:
    times = getattr(segment, "time", None)
    if times is None or len(times) != frame_count:
        return np.arange(frame_count, dtype=np.float64)
    return np.asarray(times, dtype=np.float64)


def _pan_rate(yaw: np.ndarray) -> np.ndarray:
    if yaw.size == 0:
        return np.empty(0, dtype=np.float64)
    if yaw.size == 1:
        return np.zeros(1, dtype=np.float64)
    diff = np.abs(np.diff(yaw, prepend=yaw[1]))
    return np.where(np.isfinite(diff), diff, np.inf)


def _zoom_array(aligned: dict[str, np.ndarray], frame_count: int) -> np.ndarray:
    for key in ("zoom", "zoom_factor"):
        arr = aligned.get(key)
        if arr is not None and len(arr) == frame_count:
            return np.asarray(arr, dtype=np.float64)
    return np.full(frame_count, np.nan, dtype=np.float64)


def _quality_scores(
    zoom: np.ndarray, pan_rate: np.ndarray, *, max_pan_deg_per_frame: float
) -> tuple[np.ndarray, np.ndarray, float]:
    """Return ``(zoom_penalty, pan_penalty, zoom_min)`` where lower penalty is better."""
    finite_zoom = zoom[np.isfinite(zoom)]
    if finite_zoom.size:
        zoom_min = float(np.min(finite_zoom))
        zoom_span = max(0.25, float(np.max(finite_zoom) - zoom_min))
        zoom_penalty = np.where(np.isfinite(zoom), (zoom - zoom_min) / zoom_span, 0.5)
    else:
        zoom_min = float("nan")
        zoom_penalty = np.zeros(len(pan_rate), dtype=np.float64)
    safe_pan = np.where(np.isfinite(pan_rate), pan_rate, max_pan_deg_per_frame * 4.0)
    pan_penalty = safe_pan / max(1e-6, max_pan_deg_per_frame)
    return zoom_penalty, pan_penalty, zoom_min


def _fallback_anchors(segment, frame_count: int) -> list[AnchorFrame]:
    """Early/mid/late ok frames when the segment has no gimbal telemetry."""
    if frame_count <= 0:
        return []
    ok = _ok_mask(segment, frame_count)
    times = _time_array(segment, frame_count)
    valid = np.flatnonzero(ok)
    if valid.size == 0:
        valid = np.arange(frame_count)
    fracs = (("left", "Early", 0.1), ("center", "Middle", 0.5), ("right", "Late", 0.9))
    picked: list[AnchorFrame] = []
    used: set[int] = set()
    for slot, label, frac in fracs:
        pos = int(np.clip(round(frac * (valid.size - 1)), 0, valid.size - 1))
        frame = int(valid[pos])
        if frame in used and valid.size > len(used):
            candidates = [int(f) for f in valid if int(f) not in used]
            frame = min(candidates, key=lambda f: abs(f - frame))
        if frame in used:
            continue
        used.add(frame)
        picked.append(
            AnchorFrame(
                slot=slot,
                label=label,
                frame=frame,
                time_s=float(times[frame]),
                yaw_deg=None,
                zoom_factor=None,
                pan_rate_deg_per_frame=0.0,
            )
        )
    return picked


def suggest_anchor_frames(
    segment,
    aligned: dict[str, np.ndarray] | None,
    *,
    max_pan_deg_per_frame: float = DEFAULT_MAX_PAN_DEG_PER_FRAME,
) -> list[AnchorFrame]:
    """Pick the best Left, Center, and Right calibration anchor frames from the gimbal log.

    Each slot targets a heading (``yaw_p2``, ``0°`` or midpoint, ``yaw_p98``) while strongly preferring the
    widest available zoom (lowest zoom factor) and low pan rate (no motion blur) on ``segment.ok`` frames.
    """
    times_raw = getattr(segment, "time", None)
    frame_count = len(times_raw) if times_raw is not None else 0
    if frame_count <= 0:
        return []
    if aligned is None or "yaw" not in aligned or len(aligned["yaw"]) != frame_count:
        return _fallback_anchors(segment, frame_count)

    yaw = np.asarray(aligned["yaw"], dtype=np.float64)
    ok = _ok_mask(segment, frame_count)
    times = _time_array(segment, frame_count)
    zoom = _zoom_array(aligned, frame_count)
    pan_rate = _pan_rate(yaw)

    eligible = ok & np.isfinite(yaw)
    if not eligible.any():
        eligible = np.isfinite(yaw)
    if not eligible.any():
        return _fallback_anchors(segment, frame_count)

    yaw_vals = yaw[eligible]
    yaw_lo = float(np.percentile(yaw_vals, 2))
    yaw_hi = float(np.percentile(yaw_vals, 98))
    yaw_span = max(1.0, yaw_hi - yaw_lo)
    yaw_mid = 0.0 if (yaw_lo <= 0.0 <= yaw_hi) else 0.5 * (yaw_lo + yaw_hi)

    zoom_penalty, pan_penalty, _zoom_min = _quality_scores(
        zoom, pan_rate, max_pan_deg_per_frame=max_pan_deg_per_frame
    )

    # Prefer low-pan frames first when at least a handful exist; otherwise score all eligible frames.
    calm = eligible & (pan_rate <= max_pan_deg_per_frame)
    pool_mask = calm if int(calm.sum()) >= 3 else eligible
    pool = np.flatnonzero(pool_mask)

    # Prefer wide calm frames *near* the target heading so Left/Right stay genuinely near the pan extremes
    # instead of sliding 30 degrees inward to chase a slightly wider zoom step.
    targets = (("left", "Left", yaw_lo), ("center", "Center", yaw_mid), ("right", "Right", yaw_hi))
    results: list[AnchorFrame] = []
    used: set[int] = set()
    min_gap = max(1, min(30, frame_count // 10))
    for slot, label, target_yaw in targets:
        yaw_dist = np.abs(yaw[pool] - target_yaw) / (0.08 * yaw_span)
        scores = 2.0 * zoom_penalty[pool] + 0.6 * pan_penalty[pool] + yaw_dist
        # Slight penalty for being too close to an already-chosen anchor so Left/Center/Right stay distinct.
        if used:
            for prev in used:
                scores = scores + np.where(np.abs(pool - prev) < min_gap, 5.0, 0.0)
        order = np.argsort(scores, kind="mergesort")
        chosen = None
        for idx in order:
            candidate = int(pool[idx])
            if candidate not in used:
                chosen = candidate
                break
        if chosen is None:
            continue
        used.add(chosen)
        z_val = float(zoom[chosen]) if np.isfinite(zoom[chosen]) else None
        results.append(
            AnchorFrame(
                slot=slot,
                label=label,
                frame=chosen,
                time_s=float(times[chosen]),
                yaw_deg=float(yaw[chosen]),
                zoom_factor=z_val,
                pan_rate_deg_per_frame=float(pan_rate[chosen]) if np.isfinite(pan_rate[chosen]) else 0.0,
            )
        )
    return results


def select_line_scan_frames(
    segment,
    aligned: dict[str, np.ndarray] | None,
    *,
    target_count: int = 30,
    max_pan_deg_per_frame: float = DEFAULT_MAX_PAN_DEG_PER_FRAME,
    min_spacing_frames: int = 150,
    start_frame: int = 0,
    end_frame: int | None = None,
) -> list[int]:
    """Select crisp, widest-zoom, low-pan frames spread evenly across the camera's yaw range.

    Designed for ``scripts/fit_pan_axis.py --detect-lines``: rather than scanning every Nth frame regardless of
    motion blur, zoom, or redundant headings, this bins candidate frames across yaw and picks the best frame per
    bin while respecting ``min_spacing_frames`` where possible so observations also sample different moments of
    the match.
    """
    times_raw = getattr(segment, "time", None)
    frame_count = len(times_raw) if times_raw is not None else 0
    if frame_count <= 0 or target_count <= 0:
        return []
    start = max(0, min(frame_count, int(start_frame)))
    stop = frame_count if end_frame is None else min(frame_count, max(start, int(end_frame)))
    if stop <= start:
        return []

    window = np.zeros(frame_count, dtype=bool)
    window[start:stop] = True
    ok = _ok_mask(segment, frame_count) & window

    if aligned is None or "yaw" not in aligned or len(aligned["yaw"]) != frame_count:
        valid = np.flatnonzero(ok)
        if valid.size == 0:
            valid = np.arange(start, stop)
        if valid.size <= target_count:
            return [int(f) for f in valid]
        idx = np.unique(np.linspace(0, valid.size - 1, target_count).round().astype(int))
        return [int(valid[i]) for i in idx]

    yaw = np.asarray(aligned["yaw"], dtype=np.float64)
    zoom = _zoom_array(aligned, frame_count)
    pan_rate = _pan_rate(yaw)

    eligible = ok & np.isfinite(yaw)
    if not eligible.any():
        eligible = window & np.isfinite(yaw)
    if not eligible.any():
        return []

    calm = eligible & (pan_rate <= max_pan_deg_per_frame)
    pool_mask = calm if int(calm.sum()) >= max(3, min(target_count, int(eligible.sum()))) else eligible
    pool = np.flatnonzero(pool_mask)
    if pool.size <= target_count:
        return sorted(int(f) for f in pool)

    zoom_penalty, pan_penalty, _zoom_min = _quality_scores(
        zoom, pan_rate, max_pan_deg_per_frame=max_pan_deg_per_frame
    )
    quality = 3.0 * zoom_penalty + pan_penalty

    yaw_lo = float(np.percentile(yaw[pool], 2))
    yaw_hi = float(np.percentile(yaw[pool], 98))
    if yaw_hi - yaw_lo < 1.0:
        # Essentially static heading: spread uniformly across time instead of yaw.
        edges = np.linspace(start, stop, target_count + 1)
        keys = pool.astype(np.float64)
    else:
        edges = np.linspace(yaw_lo, yaw_hi, target_count + 1)
        keys = np.clip(yaw[pool], yaw_lo, yaw_hi)

    chosen: list[int] = []
    chosen_set: set[int] = set()

    # Pass 1: best frame in each yaw bin, preferring frames spaced at least min_spacing_frames apart.
    for bin_idx in range(target_count):
        lo = edges[bin_idx]
        hi = edges[bin_idx + 1]
        if bin_idx == target_count - 1:
            in_bin = (keys >= lo) & (keys <= hi)
        else:
            in_bin = (keys >= lo) & (keys < hi)
        if not in_bin.any():
            continue
        candidates = pool[in_bin]
        order = np.argsort(quality[candidates], kind="mergesort")
        picked = None
        for idx in order:
            f = int(candidates[idx])
            if f in chosen_set:
                continue
            if all(abs(f - prev) >= min_spacing_frames for prev in chosen):
                picked = f
                break
        if picked is None:
            for idx in order:
                f = int(candidates[idx])
                if f not in chosen_set:
                    picked = f
                    break
        if picked is not None:
            chosen.append(picked)
            chosen_set.add(picked)

    # Pass 2: if some yaw bins were empty, fill up to target_count with high-quality frames far from chosen yaws.
    if len(chosen) < target_count:
        remaining = np.array([f for f in pool if int(f) not in chosen_set], dtype=int)
        while len(chosen) < target_count and remaining.size > 0:
            if yaw_hi - yaw_lo >= 1.0 and chosen:
                chosen_yaws = yaw[np.asarray(chosen, dtype=int)]
                # Distance to nearest chosen heading (normalized by bin width).
                bin_w = max(1e-3, (yaw_hi - yaw_lo) / target_count)
                min_dyaw = np.min(np.abs(yaw[remaining, None] - chosen_yaws[None, :]), axis=1) / bin_w
                # Reward yaw novelty while keeping quality strongly weighted.
                score = quality[remaining] - 0.5 * np.minimum(min_dyaw, 3.0)
            else:
                score = quality[remaining]
            best_i = int(np.argmin(score))
            picked = int(remaining[best_i])
            chosen.append(picked)
            chosen_set.add(picked)
            remaining = np.delete(remaining, best_i)

    return sorted(chosen)
