"""Saved camera & field presets: reuse pitch dimensions, goal width, and camera hints across matches.

Most matches on a club's home ground use the same tripod height, field markings, and camera lens (on this rig,
``yaw_scale`` matches to 0.04% across separate 11v11 recordings). Saving those once under ``data/presets``
(``SOCCER_PRESETS_DIR`` to override) lets a new match start with the right format, dimensions, and goal width
in one click instead of re-entering them every weekend.
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
PRESETS_DIRNAME = "presets"
PRESETS_ROOT_ENV = "SOCCER_PRESETS_DIR"


def default_presets_root() -> Path:
    """Where presets are kept: ``SOCCER_PRESETS_DIR`` when set, else ``data/presets`` in the repository."""
    override = os.environ.get(PRESETS_ROOT_ENV, "").strip()
    return Path(override).expanduser() if override else REPO_ROOT / "data" / PRESETS_DIRNAME


def preset_slug(name: str) -> str:
    """File-safe slug for a preset display name."""
    slug = re.sub(r"[^a-z0-9]+", "-", str(name).strip().casefold()).strip("-")
    return slug[:60] or "preset"


def _atomic_write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2))
    tmp.replace(path)


@dataclass(frozen=True)
class CameraFieldPreset:
    """Reusable venue + camera rig parameters for calibrating a match."""

    name: str
    format: str = "11v11"
    pitch_length_m: float = 100.0
    pitch_width_m: float = 64.0
    goal_width_m: float | None = None
    camera_height_m: float = 4.0
    yaw_scale: float | None = None
    focal_scale: float | None = None
    notes: str = ""
    updated: float = field(default_factory=time.time)

    def to_json(self) -> dict:
        return asdict(self)

    @classmethod
    def from_json(cls, data: dict) -> "CameraFieldPreset":
        return cls(
            name=str(data.get("name") or "Preset"),
            format=str(data.get("format") or "11v11"),
            pitch_length_m=float(data.get("pitch_length_m", 100.0)),
            pitch_width_m=float(data.get("pitch_width_m", 64.0)),
            goal_width_m=float(data["goal_width_m"]) if data.get("goal_width_m") is not None else None,
            camera_height_m=float(data.get("camera_height_m", 4.0)),
            yaw_scale=float(data["yaw_scale"]) if data.get("yaw_scale") is not None else None,
            focal_scale=float(data["focal_scale"]) if data.get("focal_scale") is not None else None,
            notes=str(data.get("notes") or ""),
            updated=float(data.get("updated", 0.0)),
        )


class PresetLibrary:
    """Saved camera & field presets, one JSON file per preset under a shared root."""

    def __init__(self, root: str | Path | None = None):
        self.root = Path(root) if root is not None else default_presets_root()

    def path(self, name: str) -> Path:
        return self.root / f"{preset_slug(name)}.json"

    def save(self, preset: CameraFieldPreset) -> Path:
        clean = CameraFieldPreset(
            name=preset.name.strip() or "Preset",
            format=preset.format,
            pitch_length_m=float(preset.pitch_length_m),
            pitch_width_m=float(preset.pitch_width_m),
            goal_width_m=float(preset.goal_width_m) if preset.goal_width_m is not None else None,
            camera_height_m=float(preset.camera_height_m),
            yaw_scale=float(preset.yaw_scale) if preset.yaw_scale is not None else None,
            focal_scale=float(preset.focal_scale) if preset.focal_scale is not None else None,
            notes=preset.notes.strip(),
            updated=time.time(),
        )
        target = self.path(clean.name)
        _atomic_write(target, clean.to_json())
        return target

    def load(self, name: str) -> CameraFieldPreset | None:
        target = self.path(name)
        if not target.exists():
            return None
        try:
            return CameraFieldPreset.from_json(json.loads(target.read_text()))
        except (OSError, ValueError, TypeError, KeyError):
            return None

    def delete(self, name: str) -> bool:
        target = self.path(name)
        if not target.exists():
            return False
        target.unlink()
        return True

    def list_presets(self) -> list[CameraFieldPreset]:
        if not self.root.exists():
            return []
        items: list[CameraFieldPreset] = []
        for path in sorted(self.root.glob("*.json")):
            try:
                items.append(CameraFieldPreset.from_json(json.loads(path.read_text())))
            except (OSError, ValueError, TypeError, KeyError):
                continue
        return sorted(items, key=lambda p: p.name.casefold())
