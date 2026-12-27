"""Reopening a saved match: the footage it was built from and the segment to continue.

A match record names its source as the *game's* output file (``game_10-23-11.800.mp4``), which a never-merged
game never writes. The actual recordings are the clips in the match's ``game.json``. Selecting a match must
therefore resolve the manifest - not just stat ``sources[0]`` - or the video picker stays empty and the dashboard
cannot resume the work.

The saved segment is the other half of the state: its ``meta.json`` carries the exact analyzed window, which the
dashboard uses to restore the start/length inputs (and, when the window is not one of the standard whole/half
choices, to keep using that segment directory instead of computing a new one).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from soccer_analytics.analysis.game import MANIFEST_FILE, GameRecord, find_for_video, manifest_dir
from soccer_analytics.analysis.library import MatchLibrary
from soccer_analytics.analysis.reid import REID_FILE
from soccer_analytics.geometry.gimbal_motion import PAN_MODEL_FILE

# Files written together in one pipeline step can land slightly apart on disk; ignore sub-2s ordering jitter.
MTIME_GRACE_S = 2.0


@dataclass(frozen=True)
class ArtifactStatus:
    """Status pill data for one match artifact."""

    key: str
    label: str
    state: str  # "ok", "stale", "missing", or "na"
    detail: str


@dataclass(frozen=True)
class MatchFootage:
    """What a saved match was built from, ready to seed the dashboard.

    ``videos`` are the recordings the picker should show selected. ``analysis_source`` is what Stage A reads: the
    ``game.json`` manifest for a game (so frame grabs and analysis use the game clock), or the single video for an
    ordinary match. ``saved_segment``/``window`` describe the most relevant existing analysis segment.
    """

    videos: tuple[str, ...] = ()
    analysis_source: str | None = None
    game: GameRecord | None = None
    saved_segment: str | None = None
    window: tuple[float, float] | None = None
    missing: tuple[str, ...] = ()


def _segment_meta(directory: Path) -> dict | None:
    """The segment's ``meta.json``, or None when it is absent/unreadable (an unfinished segment is not a target)."""
    try:
        payload = json.loads((directory / "meta.json").read_text())
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def _segment_window(meta: dict) -> tuple[float, float] | None:
    try:
        start, end = float(meta["start_s"]), float(meta["end_s"])
    except (KeyError, TypeError, ValueError):
        return None
    return (start, end) if end > start else None


def _saved_segment(directory: Path, record) -> tuple[str | None, tuple[float, float] | None]:
    """The segment to continue: the last one the record listed, else the newest one on disk.

    A record's ``segments`` list is append-ordered, so its last entry is the most recently produced analysis. Older
    archives (and the currently running game) can have an empty list while the segment directory exists beside the
    match, so the directory is scanned as a fallback. A segment without a readable meta is ignored: it cannot say
    what window it covers, which is exactly what the dashboard needs to restore.
    """
    recorded = [Path(entry) for entry in record.segments]
    scanned: list[Path] = []
    segments_root = directory / "segments"
    if segments_root.exists():
        scanned = [path for path in segments_root.iterdir() if path.is_dir()]

    candidates: list[tuple[Path, dict]] = []
    seen: set[Path] = set()
    for path in [*recorded, *scanned]:
        resolved = path.resolve()
        if resolved in seen or not path.is_dir():
            continue
        meta = _segment_meta(path)
        if meta is None:
            continue
        seen.add(resolved)
        candidates.append((path, meta))
    if not candidates:
        return None, None

    recorded_set = {path.resolve() for path in recorded}
    dir_resolved = directory.resolve()
    local_candidates = [
        candidate
        for candidate in candidates
        if dir_resolved in candidate[0].resolve().parents
    ]
    pool = local_candidates if local_candidates else candidates
    recorded_candidates = [candidate for candidate in pool if candidate[0].resolve() in recorded_set]
    if recorded_candidates:
        path, meta = recorded_candidates[-1]
    else:
        path, meta = max(
            pool,
            key=lambda candidate: (candidate[0] / "meta.json").stat().st_mtime_ns,
        )
    return str(path), _segment_window(meta)


def _existing_videos(clips) -> tuple[list[str], list[str]]:
    """Split a game's clips into the files that exist and the names that do not."""
    videos: list[str] = []
    missing: list[str] = []
    for clip in clips:
        path = str(Path(clip.path))
        (videos if Path(path).exists() else missing).append(path)
    return videos, missing


def match_footage(library: MatchLibrary, match_id: str) -> MatchFootage:
    """Resolve a saved match's recordings and the segment to resume.

    The match's own ``game.json`` wins: it is the archive's source of truth and its clips may be relative to the
    match directory. If there is no manifest, a recorded clip (or manifest path) is asked which game it belongs to,
    which is how a match saved from one clip still finds its siblings. Finally the segment's own ``meta.video`` is
    used, because a moved archive may have lost the record's original path but kept the analysis.
    """
    directory = library.path(match_id)
    record = library.load(match_id)

    game: GameRecord | None = None
    manifest = directory / MANIFEST_FILE
    if manifest.exists():
        try:
            game = GameRecord.load(directory)
        except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError):
            game = None

    videos: list[str] = []
    missing: list[str] = []
    source: str | None = None

    if game is not None and game.clips:
        videos, missing = _existing_videos(game.clips)
        source = str(manifest) if videos else None
    else:
        # A recorded clip (or the manifest itself) identifies its game, even when the record names the merged
        # output that a never-merged game never wrote.
        for recorded in record.sources:
            found = find_for_video(recorded)
            if found is None or not found.clips:
                continue
            game = found
            found_manifest = manifest_dir(found) / MANIFEST_FILE
            videos, missing = _existing_videos(found.clips)
            if videos:
                source = str(found_manifest) if found_manifest.exists() else str(Path(recorded))
            break
        else:
            for recorded in record.sources:
                path = str(Path(recorded))
                (videos if Path(path).exists() else missing).append(path)
            source = videos[0] if videos else None

    if not videos:
        # Last resort: the segment remembers the source it was analyzed from. This covers archives whose match
        # record lost its footage path but whose analysis (and video) are still on disk.
        segments_root = directory / "segments"
        if segments_root.exists():
            for meta_path in sorted(segments_root.glob("*/meta.json"), reverse=True):
                try:
                    meta = json.loads(meta_path.read_text())
                except (OSError, json.JSONDecodeError):
                    continue
                video = meta.get("video")
                if video and Path(video).exists():
                    videos = [str(Path(video))]
                    source = str(Path(video))
                    break

    saved_segment, window = _saved_segment(directory, record)
    return MatchFootage(
        videos=tuple(videos),
        analysis_source=source,
        game=game,
        saved_segment=saved_segment,
        window=window,
        missing=tuple(missing),
    )


def _mtime(path: Path | None) -> float | None:
    if path is None or not path.exists():
        return None
    try:
        return float(path.stat().st_mtime)
    except OSError:
        return None


def _is_newer(upstream: float | None, downstream: float | None, grace_s: float = MTIME_GRACE_S) -> bool:
    return upstream is not None and downstream is not None and upstream > downstream + grace_s


def match_artifact_health(
    match_dir: str | Path,
    segment_dir: str | Path | None = None,
    *,
    has_log: bool | None = None,
    pose_source_mismatch: bool = False,
    grace_s: float = MTIME_GRACE_S,
) -> list[ArtifactStatus]:
    """Compute status pills for Cal, Pan axis, ReID, Report, Jerseys, and Events."""
    mdir = Path(match_dir)
    sdir = Path(segment_dir) if segment_dir is not None else None

    cal_mtime = _mtime(mdir / "calibration.json")
    clicks_mtime = _mtime(mdir / "clicks.json")
    pan_mtime = _mtime(sdir / PAN_MODEL_FILE) if sdir is not None else None
    meta_mtime = _mtime(sdir / "meta.json") if sdir is not None else None
    reid_mtime = _mtime(sdir / REID_FILE) if sdir is not None else None
    report_mtime = _mtime(mdir / "report.json")
    jerseys_mtime = _mtime(mdir / "jerseys.json")
    events_mtime = _mtime(mdir / "events.json")
    lines_mtime = _mtime(mdir / "line_observations.json")

    statuses: list[ArtifactStatus] = []

    if cal_mtime is None:
        statuses.append(ArtifactStatus("cal", "Cal", "missing", "No saved calibration yet"))
    elif pose_source_mismatch:
        statuses.append(ArtifactStatus("cal", "Cal", "stale", "Fitted against a different camera-motion source"))
    elif _is_newer(pan_mtime, cal_mtime, grace_s):
        statuses.append(ArtifactStatus("cal", "Cal", "stale", "Pan axis model is newer than calibration"))
    else:
        statuses.append(ArtifactStatus("cal", "Cal", "ok", "Calibration saved"))

    if has_log is False:
        statuses.append(ArtifactStatus("pan", "Pan axis", "na", "No gimbal log for this segment"))
    elif pan_mtime is None:
        statuses.append(ArtifactStatus("pan", "Pan axis", "missing", "Using physical prior (not fitted yet)"))
    elif _is_newer(clicks_mtime, pan_mtime, grace_s):
        statuses.append(ArtifactStatus("pan", "Pan axis", "stale", "Clicks changed after pan axis fit"))
    elif _is_newer(lines_mtime, pan_mtime, grace_s):
        statuses.append(ArtifactStatus("pan", "Pan axis", "stale", "Line observations newer than pan axis fit"))
    else:
        detail = "Fitted" + (" with line observations" if lines_mtime is not None else " from clicks")
        statuses.append(ArtifactStatus("pan", "Pan axis", "ok", detail))

    if reid_mtime is None:
        statuses.append(ArtifactStatus("reid", "ReID", "missing", "OSNet ReID embeddings not extracted yet"))
    elif _is_newer(meta_mtime, reid_mtime, grace_s):
        statuses.append(ArtifactStatus("reid", "ReID", "stale", "Segment updated after ReID extraction"))
    else:
        statuses.append(ArtifactStatus("reid", "ReID", "ok", "OSNet embeddings ready"))

    if report_mtime is None:
        statuses.append(ArtifactStatus("report", "Report", "missing", "Report not built yet"))
    else:
        reasons = []
        if _is_newer(cal_mtime, report_mtime, grace_s):
            reasons.append("calibration")
        if _is_newer(pan_mtime, report_mtime, grace_s):
            reasons.append("pan axis")
        if _is_newer(reid_mtime, report_mtime, grace_s):
            reasons.append("ReID")
        if _is_newer(jerseys_mtime, report_mtime, grace_s):
            reasons.append("jerseys")
        if reasons:
            statuses.append(ArtifactStatus("report", "Report", "stale", f"Older than {', '.join(reasons)}"))
        else:
            statuses.append(ArtifactStatus("report", "Report", "ok", "Up to date"))

    if jerseys_mtime is None:
        statuses.append(ArtifactStatus("jerseys", "Jerseys", "missing", "Shirt-number scan not run yet"))
    elif _is_newer(cal_mtime, jerseys_mtime, grace_s):
        statuses.append(ArtifactStatus("jerseys", "Jerseys", "stale", "Calibration changed after jersey scan"))
    else:
        statuses.append(ArtifactStatus("jerseys", "Jerseys", "ok", "Shirt numbers scanned"))

    if events_mtime is None:
        statuses.append(ArtifactStatus("events", "Events", "missing", "No event log yet"))
    else:
        reasons = []
        if _is_newer(cal_mtime, events_mtime, grace_s):
            reasons.append("calibration")
        if _is_newer(report_mtime, events_mtime, grace_s):
            reasons.append("report")
        if reasons:
            statuses.append(ArtifactStatus("events", "Events", "stale", f"Older than {', '.join(reasons)}"))
        else:
            statuses.append(ArtifactStatus("events", "Events", "ok", "Events up to date"))

    return statuses
