"""Fit the camera's true pan axis from landmark clicks and automatic line observations.

The gimbal log gives the commanded pan, but a 4 m mast is not perfectly plumb: the camera's real pan axis is
rolled or tilted a little in its own frame. That error depends on the camera's *heading*, so the time-based drift
correction cannot remove it - clicks at one heading fit, clicks at another are rejected as outliers, and the
projected pitch slides against the white lines during a pan. This script fits a small roll/tilt/yaw-scale
neighborhood around the physical prior, using both the saved clicks and (optionally) white-line observations,
then refits the calibration through the fitted model and writes both the model sidecar and the calibration.

Usage::

    python scripts/fit_pan_axis.py --match <match id or analysis directory>
    python scripts/fit_pan_axis.py --match <...> --lines-file <line_observations.json>
    python scripts/fit_pan_axis.py --match <...> --detect-lines

``--detect-lines`` scans the whole segment once (a few minutes on a long game) and caches the observations beside
the match as ``line_observations.json``; later runs reuse the cache. Without line observations the fit uses the
clicks alone, which is enough to remove a static axis/scale error but is more sensitive to a few bad clicks.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from soccer_analytics.analysis.library import MatchLibrary  # noqa: E402
from soccer_analytics.analysis.projection import fit_segment_pan_axis, segment_poses  # noqa: E402
from soccer_analytics.analysis.stage_a import load_segment  # noqa: E402
from soccer_analytics.dashboard.pitch_clicks import landmark_table  # noqa: E402
from soccer_analytics.geometry.anchor_frames import select_line_scan_frames  # noqa: E402
from soccer_analytics.geometry.gimbal_motion import aligned_log_for_segment, save_pan_model  # noqa: E402
from soccer_analytics.geometry.pitch_calibration import Landmark  # noqa: E402
from soccer_analytics.geometry.pitch_lines import (  # noqa: E402
    LineObservation,
    detect_line_observations,
    observations_to_landmarks,
)

CAMERA_HEIGHT_M = 4.0
LINE_FILE = "line_observations.json"


def _landmarks_from_clicks(clicks: list[dict], table: dict[str, tuple[float, float]]) -> list[Landmark]:
    out: list[Landmark] = []
    for click in clicks:
        label = click.get("label")
        if not label or label not in table:
            continue
        x, y = table[label]
        out.append(
            Landmark(
                frame=int(click["frame"]),
                u=float(click["u"]),
                v=float(click["v"]),
                pitch_x=float(x),
                pitch_y=float(y),
                label=str(label),
            )
        )
    return out


def _load_line_landmarks(path: Path) -> list[Landmark]:
    observations = [
        LineObservation(
            frame=int(row["frame"]),
            u=float(row["u"]),
            v=float(row["v"]),
            pitch_x=float(row["pitch_x"]),
            pitch_y=float(row["pitch_y"]),
            direction=tuple(float(v) for v in row["direction"]),
            label=str(row.get("label", "line")),
            contrast=float(row.get("contrast", 0.0)),
        )
        for row in json.loads(path.read_text())
    ]
    return observations_to_landmarks(observations)


def _print_click_residuals(calibration, labels: list[str], title: str) -> None:
    print(f"{title}: RMS {calibration.rms_error_m:.3f} m, excluded {len(calibration.excluded)}")
    for index, (label, residual) in enumerate(zip(labels, calibration.residuals_m)):
        flag = " EXCLUDED" if index in calibration.excluded else ""
        print(f"  {index:2d} {label:28s} {residual:6.2f} m{flag}")


def _write_status(path: Path | None, *, state: str, stage: str, progress: float, message: str, error: str = "") -> None:
    if path is None:
        return
    payload: dict = {
        "state": state,
        "stage": stage,
        "progress": max(0.0, min(1.0, float(progress))),
        "message": message,
        "updated": time.time(),
    }
    if error:
        payload["error"] = error
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload))
    tmp.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--match", required=True, help="match id, or the path to its analysis directory")
    parser.add_argument("--segment", default=None, help="segment directory (default: the match's first one)")
    parser.add_argument("--lines-file", default=None, help=f"line observations JSON (default: <match>/{LINE_FILE})")
    parser.add_argument("--detect-lines", action="store_true", help="scan the video for white-line observations")
    parser.add_argument(
        "--line-count",
        type=int,
        default=30,
        help="target number of auto-selected crisp wide-zoom frames spread across yaw (default: 30)",
    )
    parser.add_argument(
        "--line-stride",
        type=int,
        default=None,
        help="override auto frame selection with a uniform frame stride for --detect-lines",
    )
    parser.add_argument("--line-start", type=int, default=0, help="first analysis frame to scan for lines")
    parser.add_argument("--line-end", type=int, default=None, help="one past the last analysis frame to scan")
    parser.add_argument("--height", type=float, default=CAMERA_HEIGHT_M, help="rig height in meters (known)")
    parser.add_argument("--status", default=None, help="optional JSON status file updated as the scan runs")
    parser.add_argument("--dry-run", action="store_true", help="report the fit without writing calibration/sidecar")
    args = parser.parse_args()

    status_path = Path(args.status) if args.status else None
    _write_status(status_path, state="running", stage="load", progress=0.02, message="Loading match and segment...")

    started = time.time()
    library = MatchLibrary()
    record = library.load(args.match)
    match_dir = library.path(args.match)
    calibration = library.load_calibration(args.match)
    if calibration is None:
        _write_status(status_path, state="error", stage="error", progress=0.0, message="No calibration saved yet.", error="register the pitch first")
        print(f"no calibration saved for {args.match}: register the pitch first", file=sys.stderr)
        return 1
    segment_dir = Path(args.segment) if args.segment else Path(record.segments[0])
    segment = load_segment(segment_dir)
    print(f"loaded {segment_dir.name} in {time.time() - started:.0f}s", flush=True)

    aligned = aligned_log_for_segment(segment)
    if aligned is None:
        _write_status(status_path, state="error", stage="error", progress=0.0, message="This segment has no gimbal log.", error="no gimbal log")
        print("this segment has no gimbal log; there is no pan model to fit", file=sys.stderr)
        return 1

    table = landmark_table(
        record.pitch_length_m,
        record.pitch_width_m,
        format_name=record.format,
        goal_width_m=getattr(record, "goal_width_m", None),
    )
    click_landmarks = _landmarks_from_clicks(library.load_clicks(args.match), table)
    if len(click_landmarks) < 4:
        _write_status(status_path, state="error", stage="error", progress=0.0, message="Need at least 4 clicks.", error="too few clicks")
        print(f"only {len(click_landmarks)} usable clicks; need at least 4", file=sys.stderr)
        return 1
    print(f"{len(click_landmarks)} clicks", flush=True)

    lines_file = Path(args.lines_file) if args.lines_file else match_dir / LINE_FILE
    line_landmarks: list[Landmark] = []
    scan_frames: list[int] | None = None
    if args.detect_lines:
        print("scanning for line observations (one decode pass)...", flush=True)
        # If the archive moved since Stage A ran, fall back to the game.json beside the match directory.
        stored_video = str(segment.meta.get("video") or "")
        if not stored_video or not Path(stored_video).exists():
            candidate = match_dir / "game.json"
            if candidate.exists():
                segment.meta["video"] = str(candidate)
        if args.line_stride is None:
            scan_frames = select_line_scan_frames(
                segment,
                aligned,
                target_count=args.line_count,
                start_frame=args.line_start,
                end_frame=args.line_end,
            )
            print(
                f"auto-selected {len(scan_frames)} crisp low-pan frames across yaw"
                + (f" (range {scan_frames[0]}..{scan_frames[-1]})" if scan_frames else ""),
                flush=True,
            )
        _write_status(status_path, state="running", stage="lines", progress=0.08, message="Scanning video for white lines...")
        observations = detect_line_observations(
            segment,
            calibration,
            *segment_poses(segment, pan_model=calibration.pan_axis_model()),
            length_m=record.pitch_length_m,
            width_m=record.pitch_width_m,
            format_name=record.format,
            stride=args.line_stride if args.line_stride is not None else 200,
            start_frame=args.line_start,
            end_frame=args.line_end,
            frames=scan_frames,
            on_progress=lambda fraction: _write_status(
                status_path,
                state="running",
                stage="lines",
                progress=0.08 + 0.72 * float(fraction),
                message=f"Scanning video for white lines ({int(round(100 * float(fraction)))}%)...",
            ),
        )
        line_landmarks = observations_to_landmarks(observations)
        payload = [
            {
                "frame": o.frame,
                "u": o.u,
                "v": o.v,
                "pitch_x": o.pitch_x,
                "pitch_y": o.pitch_y,
                "direction": list(o.direction),
                "label": o.label,
                "contrast": o.contrast,
            }
            for o in observations
        ]
        lines_file.parent.mkdir(parents=True, exist_ok=True)
        lines_file.write_text(json.dumps(payload))
        print(f"wrote {len(observations)} line observations to {lines_file}", flush=True)
    elif lines_file.exists():
        line_landmarks = _load_line_landmarks(lines_file)
        print(f"{len(line_landmarks)} line observations from {lines_file}", flush=True)
    else:
        print("no line observations supplied; fitting from clicks alone", flush=True)

    all_landmarks = click_landmarks + line_landmarks
    click_count = len(click_landmarks)
    before_excluded = tuple(i for i in calibration.excluded if i < click_count)
    before_inliers = [
        r for i, r in enumerate(calibration.residuals_m[:click_count]) if i not in before_excluded
    ]
    before_click_rms = float(np.sqrt(np.mean(np.square(before_inliers)))) if before_inliers else float("nan")
    before_scale = (
        float(calibration.pan_model["scale"])
        if calibration.pan_model and "scale" in calibration.pan_model
        else None
    )

    _write_status(status_path, state="running", stage="fit", progress=0.85, message=f"Fitting pan axis with {len(line_landmarks)} line observation(s)...")
    fit_started = time.time()
    result = fit_segment_pan_axis(segment, all_landmarks, fixed_height_m=args.height)
    if result is None:
        _write_status(status_path, state="error", stage="error", progress=0.85, message="The pan-axis fit could not place a camera.", error="fit failed")
        print("the 3-DOF fit could not place a camera through these landmarks", file=sys.stderr)
        return 1
    refined, _q_model, _focal_model, fit = result
    print(
        f"3-DOF fit: trimmed RMS {fit.rms_m:.3f} m, {fit.evaluations} evaluations in "
        f"{time.time() - fit_started:.0f}s",
        flush=True,
    )
    print(f"  axis {np.round(fit.model.axis, 4)} scale {fit.model.scale:.4f}", flush=True)
    click_residuals = refined.residuals_m[:click_count]
    click_excluded = tuple(i for i in refined.excluded if i < click_count)
    after_inliers = [r for i, r in enumerate(click_residuals) if i not in click_excluded]
    click_rms = float(np.sqrt(np.mean(np.square(after_inliers)))) if after_inliers else float("nan")
    scale_summary = (
        f"scale {before_scale:.4f} -> {fit.model.scale:.4f}"
        if before_scale is not None
        else f"scale {fit.model.scale:.4f}"
    )
    print(
        f"before -> after: click RMS {before_click_rms:.3f} -> {click_rms:.3f} m, "
        f"excluded {len(before_excluded)} -> {len(click_excluded)}, {scale_summary}, "
        f"lines {len(line_landmarks)}",
        flush=True,
    )
    _print_click_residuals(refined, [lm.label for lm in click_landmarks], "refit clicks")

    if args.dry_run:
        print("dry run: nothing written", flush=True)
        return 0

    save_pan_model(segment, fit.model)
    library.save_calibration(args.match, refined)
    diagnostic = {
        "fitted_model": fit.model.to_json(),
        "trimmed_rms_m": fit.rms_m,
        "before_click_rms_m": before_click_rms if np.isfinite(before_click_rms) else None,
        "before_click_excluded": list(before_excluded),
        "before_scale": before_scale,
        "click_rms_m": click_rms if np.isfinite(click_rms) else None,
        "click_residuals_m": list(click_residuals),
        "click_excluded": list(click_excluded),
        "line_observations": len(line_landmarks),
        "scan_frames": len(scan_frames) if scan_frames is not None else None,
        "height_m": args.height,
    }
    (match_dir / "pan_axis_fit.json").write_text(json.dumps(diagnostic, indent=2))
    _write_status(
        status_path,
        state="done",
        stage="done",
        progress=1.0,
        message=(
            f"Saved pan axis ({len(line_landmarks)} line obs, "
            f"RMS {before_click_rms:.2f} -> {click_rms:.2f} m, "
            f"excl {len(before_excluded)} -> {len(click_excluded)})."
        ),
    )
    print(f"saved {match_dir / 'calibration.json'}, {segment_dir / 'pan_model.json'}, and pan_axis_fit.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
