"""Extract OSNet appearance embeddings for a Stage A segment in one streaming pass.

Writes ``<segment_dir>/reid.npz`` keyed by Stage A ``det_row`` (``PitchDetections.det_index``), so embeddings
stay valid across pitch-calibration refits and Stage B rebuilds without re-reading the video.

Crop selection operates directly on Stage A's BoT-SORT tracks (``det_track``): for every track with at least
``--min-obs`` detections, up to ``--max-per-track`` frames are scheduled favoring the largest clear boxes while
spanning the track's lifetime (early, middle, late). One sequential NVDEC pass reads the video once, crops the
scheduled boxes, batches them through OSNet x1.0 on CUDA, and writes ``reid.npz`` atomically.

Usage::

    .venv/bin/python scripts/extract_reid.py --segment <segment_dir> [--model osnet_x1_0_sportsmot]
    .venv/bin/python scripts/extract_reid.py --match <match_id> [--status <status.json>]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from soccer_analytics.analysis.library import MatchLibrary  # noqa: E402
from soccer_analytics.analysis.reid import (  # noqa: E402
    DEFAULT_MODEL,
    REID_FILE,
    ReIDEncoder,
    save_reid_sidecar,
)
from soccer_analytics.analysis.stage_a import FLOOR_WIDTH, load_segment  # noqa: E402
from soccer_analytics.ingest.source import open_reader  # noqa: E402


def select_reid_crops(
    det_frame: np.ndarray,
    det_box: np.ndarray,
    det_conf: np.ndarray,
    det_track: np.ndarray,
    *,
    min_height_px: float = 40.0,
    max_height_px: float = 260.0,
    min_conf: float = 0.35,
    min_obs: int = 4,
    max_per_track: int = 4,
    sample_stride: int = 1,
) -> dict[int, list[tuple[int, np.ndarray]]]:
    """Choose representative ``(det_row, box)`` crops per frame across Stage A tracks.

    Boxes are normalized by frame width; ``min_height_px`` / ``max_height_px`` are evaluated at
    ``FLOOR_WIDTH`` (1920). Short tracks below ``min_obs`` are skipped; tracks without ``det_track``
    (v1 segments) fall back to uniform frame sampling.
    """
    heights = (det_box[:, 3] - det_box[:, 1]) * FLOOR_WIDTH
    eligible = np.flatnonzero(
        (heights >= float(min_height_px))
        & (heights <= float(max_height_px))
        & (det_conf >= float(min_conf))
    )
    if sample_stride > 1:
        eligible = eligible[(det_frame[eligible] % int(sample_stride)) == 0]
    if len(eligible) == 0:
        return {}

    has_tracks = det_track is not None and len(det_track) == len(det_frame) and bool(np.any(det_track[eligible] >= 0))
    selected_rows: list[int] = []
    if has_tracks:
        by_track: dict[int, list[int]] = defaultdict(list)
        for row in eligible:
            tid = int(det_track[row])
            if tid >= 0:
                by_track[tid].append(int(row))
        for rows in by_track.values():
            if len(rows) < min_obs:
                continue
            rows_arr = np.asarray(rows, dtype=np.int32)
            order = np.argsort(det_frame[rows_arr], kind="stable")
            rows_arr = rows_arr[order]
            if len(rows_arr) <= max_per_track:
                chosen = rows_arr
            else:
                # Favor upper-half box heights so OSNet sees clearer players, while spreading picks across time
                # so both ends of a track (before and after lighting/pose shifts) are represented.
                rh = heights[rows_arr]
                keep_q = np.flatnonzero(rh >= np.quantile(rh, 0.45))
                pool = rows_arr[keep_q] if len(keep_q) >= max_per_track else rows_arr
                idx = np.unique(np.linspace(0, len(pool) - 1, max_per_track).round().astype(int))
                chosen = pool[idx]
            selected_rows.extend(int(r) for r in chosen)
    else:
        selected_rows = [int(r) for r in eligible]

    by_frame: dict[int, list[tuple[int, np.ndarray]]] = defaultdict(list)
    for row in selected_rows:
        by_frame[int(det_frame[row])].append((row, np.asarray(det_box[row], dtype=np.float32)))
    return dict(sorted(by_frame.items()))


def _write_status(path: Path | None, payload: dict) -> None:
    if path is None:
        return
    try:
        payload = dict(payload, updated=time.time())
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload))
        os.replace(tmp, path)
    except OSError as exc:
        print(f"[reid] warning: status write failed ({type(exc).__name__}: {exc})", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--segment", default=None, help="Stage A segment directory")
    parser.add_argument("--match", default=None, help="match id (resolves its first segment)")
    parser.add_argument("--video", default=None, help="override video/game.json source path")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"pretrained OSNet model (default: {DEFAULT_MODEL})")
    parser.add_argument("--weights", default=None, help="optional local checkpoint path")
    parser.add_argument("--width", type=int, default=1920, help="decode width for cropping")
    parser.add_argument("--min-height-px", type=float, default=40.0, help="minimum box height at 1920 width")
    parser.add_argument("--max-height-px", type=float, default=260.0, help="maximum box height at 1920 width")
    parser.add_argument("--min-obs", type=int, default=4, help="minimum eligible detections per BoT-SORT track")
    parser.add_argument("--max-per-track", type=int, default=4, help="representative crops per BoT-SORT track")
    parser.add_argument("--batch-size", type=int, default=64, help="GPU inference batch size")
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--hflip", action="store_true", help="average embeddings with horizontal flips (2x slower)")
    parser.add_argument("--status", default=None, help="optional atomic JSON progress status path")
    parser.add_argument("--dry-run", action="store_true", help="plan crop selection without decoding video")
    return parser.parse_args()


def _resolve_video(segment_meta: dict, segment_dir: Path, override: str | None) -> str:
    if override:
        return override
    stored = str(segment_meta.get("video") or "")
    if stored and Path(stored).exists():
        return stored
    game_json = segment_dir.parent.parent / "game.json"
    if game_json.exists():
        return str(game_json)
    return stored


def main() -> int:
    args = parse_args()
    if not args.segment and not args.match:
        print("pass --segment or --match", file=sys.stderr)
        return 2
    if args.segment:
        segment_dir = Path(args.segment)
    else:
        library = MatchLibrary()
        record = library.load(args.match)
        if not record.segments:
            print(f"no segments for match {args.match}", file=sys.stderr)
            return 1
        segment_dir = Path(record.segments[0])
    status_path = Path(args.status) if args.status else None

    started = time.time()
    _write_status(status_path, {"state": "running", "stage": "load", "progress": 0.0, "message": "Loading segment..."})
    segment = load_segment(segment_dir)
    video_source = _resolve_video(segment.meta, segment_dir, args.video)
    by_frame = select_reid_crops(
        segment.det_frame,
        segment.det_box,
        segment.det_conf,
        segment.det_track,
        min_height_px=args.min_height_px,
        max_height_px=args.max_height_px,
        min_obs=args.min_obs,
        max_per_track=args.max_per_track,
    )
    total_crops = sum(len(items) for items in by_frame.values())
    print(
        f"Planned {total_crops} crops across {len(by_frame)} frames "
        f"(segment {segment_dir.name}, {len(segment.time)} frames, {len(segment.det_frame)} dets)",
        flush=True,
    )
    if args.dry_run or total_crops == 0:
        _write_status(
            status_path,
            {"state": "done", "stage": "dry_run" if args.dry_run else "empty", "progress": 1.0,
             "message": f"Planned {total_crops} crops."},
        )
        return 0

    _write_status(
        status_path,
        {"state": "running", "stage": "model", "progress": 0.05, "message": f"Loading {args.model}..."},
    )
    encoder = ReIDEncoder(
        model=args.model,
        weights=args.weights,
        device=args.device,
        hflip=args.hflip,
        batch_size=args.batch_size,
    )

    fps = float(segment.meta["fps"])
    start_s = float(segment.meta["start_s"])
    min_frame = min(by_frame)
    max_frame = max(by_frame)
    span_start_s = start_s + min_frame / fps
    span_duration_s = (max_frame - min_frame + 1) / fps + 0.5
    reader = open_reader(
        video_source,
        fps=fps,
        width=int(args.width),
        start_s=span_start_s,
        duration_s=span_duration_s,
    )

    pending_rows: list[int] = []
    pending_frames: list[int] = []
    pending_crops: list[np.ndarray] = []
    out_rows: list[np.ndarray] = []
    out_frames: list[np.ndarray] = []
    out_embs: list[np.ndarray] = []
    done_crops = 0
    flush_size = max(128, args.batch_size * 4)
    last_log = time.time()

    def flush() -> None:
        nonlocal done_crops, last_log
        if not pending_crops:
            return
        emb = encoder.encode(pending_crops)
        out_rows.append(np.asarray(pending_rows, dtype=np.int32))
        out_frames.append(np.asarray(pending_frames, dtype=np.int32))
        out_embs.append(emb)
        done_crops += len(pending_crops)
        pending_rows.clear()
        pending_frames.clear()
        pending_crops.clear()
        frac = done_crops / max(1, total_crops)
        elapsed = max(time.time() - started, 1e-6)
        _write_status(
            status_path,
            {
                "state": "running",
                "stage": "extract",
                "progress": 0.05 + 0.90 * frac,
                "crops_done": done_crops,
                "crops_total": total_crops,
                "message": f"Embedded {done_crops:,}/{total_crops:,} crops ({done_crops / elapsed:.0f}/s)",
            },
        )
        if time.time() - last_log >= 15.0:
            last_log = time.time()
            print(
                f"  [{100 * frac:5.1f}%] {done_crops:,}/{total_crops:,} crops ({elapsed:.0f}s elapsed)",
                flush=True,
            )

    try:
        for offset, (_ts, frame) in enumerate(reader.frames()):
            frame_idx = min_frame + offset
            if frame_idx > max_frame:
                break
            targets = by_frame.get(frame_idx)
            if not targets:
                continue
            h, w = frame.shape[:2]
            for det_row, box in targets:
                x1, y1, x2, y2 = (float(v) * w for v in box)
                xi1 = max(0, int(np.floor(x1)))
                yi1 = max(0, int(np.floor(y1)))
                xi2 = min(w, int(np.ceil(x2)))
                yi2 = min(h, int(np.ceil(y2)))
                if xi2 - xi1 < 8 or yi2 - yi1 < 16:
                    continue
                pending_rows.append(det_row)
                pending_frames.append(frame_idx)
                pending_crops.append(frame[yi1:yi2, xi1:xi2].copy())
            if len(pending_crops) >= flush_size:
                flush()
        flush()
    except Exception as exc:
        _write_status(
            status_path,
            {"state": "error", "stage": "extract", "error": f"{type(exc).__name__}: {exc}", "message": str(exc)},
        )
        raise

    if not out_rows:
        _write_status(status_path, {"state": "error", "message": "No valid player crops were decoded."})
        print("No valid player crops were decoded.", file=sys.stderr)
        return 1

    all_rows = np.concatenate(out_rows)
    all_frames = np.concatenate(out_frames)
    all_embs = np.concatenate(out_embs, axis=0)
    meta = {
        "model": encoder.model_name,
        "weights": encoder.weights_path.name,
        "hflip": bool(args.hflip),
        "decode_width": int(args.width),
        "min_height_px": float(args.min_height_px),
        "max_per_track": int(args.max_per_track),
        "total_frames": int(len(segment.time)),
        "num_detections": int(len(segment.det_frame)),
        "crops": int(len(all_rows)),
        "created_at": time.time(),
    }
    target = save_reid_sidecar(segment_dir, all_rows, all_frames, all_embs, meta)
    elapsed = time.time() - started
    msg = f"Saved {len(all_rows):,} ReID embeddings to {REID_FILE} ({target.stat().st_size / 1e6:.1f} MB) in {elapsed:.0f}s."
    print(msg, flush=True)
    _write_status(
        status_path,
        {"state": "done", "stage": "done", "progress": 1.0, "crops_done": int(len(all_rows)),
         "crops_total": total_crops, "message": msg},
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
