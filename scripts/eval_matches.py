"""Evaluate saved matches objectively: calibration generalization, track fragmentation, and event verdicts.

A single command turns every geometry, tracking, or detector change into numbers across real matches instead of
eyeballing one replay at a time::

    .venv/bin/python scripts/eval_matches.py --root /srv/storage/home_video/Xbot
    .venv/bin/python scripts/eval_matches.py --root /srv/storage/home_video/Xbot --lofo

Metrics reported per match:

* **Calibration** — saved RMS, median inlier residual, excluded count, and (with ``--lofo``) leave-one-frame-out
  ground error (meters) across anchor frames using the match's saved ``pan_model`` and drift-free ``+Zoom:`` focal.
* **Tracking** — total tracks on field, median/p90/max duration (seconds), fraction of tracks unassigned to a team
  (``team == -1``), and top-N track time share (where N = ``2 * players_per_side``, e.g. 18 for 9v9 or 22 for
  11v11).
* **Events & whistles** — total tags vs auto-detections, and accepted/rejected verdict counts when reviewed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from soccer_analytics.analysis.library import MatchLibrary  # noqa: E402
from soccer_analytics.analysis.projection import segment_poses  # noqa: E402
from soccer_analytics.analysis.stage_a import load_segment  # noqa: E402
from soccer_analytics.dashboard.pitch_clicks import landmark_table  # noqa: E402
from soccer_analytics.geometry.pitch_calibration import Landmark, calibrate, pixels_to_pitch  # noqa: E402


def _format_players(format_name: str | None) -> int:
    key = str(format_name or "11v11").strip().lower()
    if "5v5" in key:
        return 10
    if "7v7" in key:
        return 14
    if "9v9" in key:
        return 18
    return 22


def _discover_match_dirs(root: Path) -> list[Path]:
    return sorted(p.parent for p in root.glob("*/analysis/*/match.json"))


def _calibration_metrics(match_dir: Path, record_raw: dict, *, run_lofo: bool) -> dict:
    cal_path = match_dir / "calibration.json"
    if not cal_path.exists():
        return {"present": False}
    cal = json.loads(cal_path.read_text())
    residuals = cal.get("residuals_m") or []
    excluded = set(cal.get("excluded") or [])
    inliers = [float(r) for i, r in enumerate(residuals) if i not in excluded]
    out: dict = {
        "present": True,
        "rms_m": float(cal.get("rms_error_m", float("nan"))),
        "med_m": float(np.median(inliers)) if inliers else float("nan"),
        "excluded": len(excluded),
        "total": len(residuals),
        "has_pan_model": bool(cal.get("pan_model")),
    }
    if not run_lofo:
        return out
    library = MatchLibrary()
    saved_cal = library.load_calibration(str(match_dir))
    clicks = library.load_clicks(str(match_dir))
    segs = [
        match_dir / s
        for s in (record_raw.get("segments") or [])
        if (match_dir / s).is_dir() and "superseded" not in s
    ]
    if saved_cal is None or not segs:
        return out
    table = landmark_table(
        record_raw["pitch_length_m"],
        record_raw["pitch_width_m"],
        format_name=record_raw.get("format"),
        goal_width_m=record_raw.get("goal_width_m"),
    )
    lms = [
        Landmark(
            frame=int(c["frame"]),
            u=float(c["u"]),
            v=float(c["v"]),
            pitch_x=table[c["label"]][0],
            pitch_y=table[c["label"]][1],
            label=c["label"],
        )
        for c in clicks
        if c.get("label") in table
    ]
    frames = sorted({lm.frame for lm in lms})
    if len(frames) < 3:
        return out
    seg = load_segment(segs[-1])
    q, focal = segment_poses(seg, pan_model=saved_cal.pan_axis_model())
    lofo_errs: list[float] = []
    for held in frames:
        train = [lm for lm in lms if lm.frame != held]
        test = [lm for lm in lms if lm.frame == held]
        if len(train) < 4:
            continue
        chain = {lm.frame: (q[lm.frame], float(focal[lm.frame])) for lm in train}
        try:
            fit = calibrate(
                train,
                chain,
                seg.aspect,
                correct_drift=True,
                fixed_height_m=float(saved_cal.position[2]),
                pose_source=saved_cal.pose_source,
            )
        except Exception:  # noqa: BLE001 - infeasible fold is skipped, not fatal
            continue
        qf, ff = fit.corrected_frame(q[held], float(focal[held]), held)
        uv = np.array([[lm.u, lm.v] for lm in test], dtype=np.float64)
        gt = np.array([[lm.pitch_x, lm.pitch_y] for lm in test], dtype=np.float64)
        pred, ok = pixels_to_pitch(fit, uv, qf, ff)
        for i in range(len(test)):
            if ok[i]:
                lofo_errs.append(float(np.linalg.norm(pred[i] - gt[i])))
    if lofo_errs:
        out["lofo_med_m"] = float(np.median(lofo_errs))
        out["lofo_p90_m"] = float(np.percentile(lofo_errs, 90))
        out["lofo_n"] = len(lofo_errs)
    return out


def _tracking_metrics(match_dir: Path, format_name: str | None) -> dict:
    replay_path = match_dir / "replay.json"
    if not replay_path.exists():
        return {"present": False}
    replay = json.loads(replay_path.read_text())
    players = replay.get("players") or []
    if not players:
        return {"present": False}
    durations = np.array([float((p.get("stats") or {}).get("time_s", 0.0)) for p in players], dtype=np.float64)
    total_time = float(durations.sum())
    n_expected = _format_players(format_name)
    top_n_time = float(np.sort(durations)[-n_expected:].sum()) if len(durations) else 0.0
    unassigned = sum(1 for p in players if int(p.get("team", -1)) < 0)
    return {
        "present": True,
        "tracks": len(players),
        "med_s": float(np.median(durations)),
        "p90_s": float(np.percentile(durations, 90)),
        "max_s": float(durations.max()),
        "unassigned_pct": 100.0 * unassigned / max(1, len(players)),
        "top_n": n_expected,
        "top_n_share_pct": 100.0 * top_n_time / max(total_time, 1e-6),
        "has_ball": bool(replay.get("ball")),
        "has_reid": any((p / "reid.npz").exists() for p in (match_dir / "segments").glob("*") if p.is_dir()),
    }


def _event_metrics(match_dir: Path) -> dict:
    events_path = match_dir / "events.json"
    if not events_path.exists():
        return {"present": False}
    raw = json.loads(events_path.read_text())
    events = raw.get("events") if isinstance(raw, dict) else raw
    events = events or []
    manual = [e for e in events if e.get("source") == "manual"]
    auto = [e for e in events if e.get("source") != "manual"]
    accepted = sum(1 for e in auto if e.get("verdict") == "true")
    rejected = sum(1 for e in auto if e.get("verdict") == "false")
    return {
        "present": True,
        "manual": len(manual),
        "auto": len(auto),
        "accepted": accepted,
        "rejected": rejected,
    }


def evaluate_root(root: Path, *, run_lofo: bool = False) -> list[dict]:
    rows: list[dict] = []
    for match_dir in _discover_match_dirs(root):
        record_raw = json.loads((match_dir / "match.json").read_text())
        rows.append(
            {
                "match": str(match_dir.relative_to(root)),
                "format": record_raw.get("format") or "11v11",
                "calibration": _calibration_metrics(match_dir, record_raw, run_lofo=run_lofo),
                "tracking": _tracking_metrics(match_dir, record_raw.get("format")),
                "events": _event_metrics(match_dir),
            }
        )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", required=True, help="footage root containing YYYY-MM-DD/analysis/<match>/")
    parser.add_argument("--lofo", action="store_true", help="compute leave-one-frame-out calibration error")
    parser.add_argument("--json", action="store_true", help="print results as JSON")
    args = parser.parse_args()

    rows = evaluate_root(Path(args.root), run_lofo=args.lofo)
    if args.json:
        print(json.dumps(rows, indent=2))
        return 0
    if not rows:
        print(f"no matches found under {args.root}")
        return 1
    for row in rows:
        print(f"\n=== {row['match']} ({row['format']}) ===")
        cal = row["calibration"]
        if cal.get("present"):
            line = (
                f"  cal  : rms={cal['rms_m']:.3f}m med={cal['med_m']:.3f}m "
                f"excl={cal['excluded']}/{cal['total']} pan_model={'yes' if cal['has_pan_model'] else 'no'}"
            )
            if "lofo_med_m" in cal:
                line += f" | lofo med={cal['lofo_med_m']:.2f}m p90={cal['lofo_p90_m']:.2f}m (n={cal['lofo_n']})"
            print(line)
        else:
            print("  cal  : none")
        trk = row["tracking"]
        if trk.get("present"):
            print(
                f"  track: {trk['tracks']} tracks | dur med={trk['med_s']:.1f}s p90={trk['p90_s']:.1f}s "
                f"max={trk['max_s']:.0f}s | unassigned={trk['unassigned_pct']:.1f}% | "
                f"top-{trk['top_n']} share={trk['top_n_share_pct']:.1f}% | "
                f"ball={'yes' if trk['has_ball'] else 'no'} | reid={'yes' if trk['has_reid'] else 'no'}"
            )
        else:
            print("  track: none")
        ev = row["events"]
        if ev.get("present"):
            print(
                f"  event: manual={ev['manual']} auto={ev['auto']} "
                f"(accepted={ev['accepted']} rejected={ev['rejected']})"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
