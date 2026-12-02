"""Mixamo clip catalog: classify locomotion vs stationary and resolve speeds.

Root-motion FBXs (In Place unchecked) should be measured via
``tools/measure_mixamo_root_motion.py``. Until measured, ``prior_speed_mps``
from community hip-travel notes is used. Playback still mutes bone locs
(Blender Mixamo axes) and projects measured/prior speed along a safe path —
Method-1 equivalent without the GUI Mixamo Rig add-on.
"""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence


_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_CATALOG = _ROOT / "configs" / "mixamo_catalog.json"


@dataclass(frozen=True)
class MixamoClip:
    id: str
    fbx: str
    class_name: str  # locomotion | stationary | transition
    loopable: bool
    prior_speed_mps: float
    measured_speed_mps: float | None
    source: str = ""

    @property
    def speed_mps(self) -> float:
        if self.measured_speed_mps is not None and float(self.measured_speed_mps) > 0.05:
            return float(self.measured_speed_mps)
        return float(self.prior_speed_mps)

    @property
    def is_locomotion(self) -> bool:
        return self.class_name == "locomotion"

    def resolve_path(self, mixamo_dir: Path) -> Path:
        return Path(mixamo_dir) / self.fbx

    def as_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["class"] = d.pop("class_name")
        d["speed_mps"] = self.speed_mps
        return d


def load_catalog(path: Path | None = None) -> dict[str, Any]:
    cfg = Path(path) if path is not None else _DEFAULT_CATALOG
    if not cfg.is_file():
        return {"clips": [], "speed_sources": {}}
    return json.loads(cfg.read_text())


def list_clips(path: Path | None = None) -> list[MixamoClip]:
    raw = load_catalog(path)
    out: list[MixamoClip] = []
    for spec in raw.get("clips") or []:
        if not isinstance(spec, Mapping):
            continue
        out.append(
            MixamoClip(
                id=str(spec.get("id") or Path(str(spec.get("fbx") or "clip")).stem),
                fbx=str(spec.get("fbx") or ""),
                class_name=str(spec.get("class") or "stationary").lower(),
                loopable=bool(spec.get("loopable", True)),
                prior_speed_mps=float(spec.get("prior_speed_mps") or 0.0),
                measured_speed_mps=(
                    None
                    if spec.get("measured_speed_mps") is None
                    else float(spec.get("measured_speed_mps"))
                ),
                source=str(spec.get("source") or ""),
            )
        )
    return out


def clips_on_disk(
    mixamo_dir: Path,
    *,
    class_name: str | None = None,
    catalog_path: Path | None = None,
) -> list[MixamoClip]:
    """Catalog entries whose FBX exists under mixamo_dir."""
    mixamo_dir = Path(mixamo_dir)
    found: list[MixamoClip] = []
    for clip in list_clips(catalog_path):
        if class_name and clip.class_name != class_name:
            continue
        if clip.resolve_path(mixamo_dir).is_file():
            found.append(clip)
    return found


def pick_locomotion_clip(
    mixamo_dir: Path,
    *,
    rng: random.Random | None = None,
    prefer_ids: Sequence[str] | None = None,
    catalog_path: Path | None = None,
) -> MixamoClip | None:
    """Pick a random on-disk locomotion clip (Walking / Jogging / Running…)."""
    rng = rng or random.Random()
    available = clips_on_disk(mixamo_dir, class_name="locomotion", catalog_path=catalog_path)
    if not available:
        # Fallback: Walking.fbx even if not in catalog
        for name in ("Walking.fbx", "YBot_Walking.fbx"):
            p = Path(mixamo_dir) / name
            if p.is_file():
                return MixamoClip(
                    id=p.stem.lower(),
                    fbx=name,
                    class_name="locomotion",
                    loopable=True,
                    prior_speed_mps=1.8,
                    measured_speed_mps=None,
                    source="filesystem fallback",
                )
        return None
    if prefer_ids:
        preferred = [c for c in available if c.id in set(prefer_ids)]
        if preferred:
            available = preferred
    # Prefer canonical Walking over YBot when both exist (unless prefer_ids set).
    if prefer_ids is None and len(available) > 1:
        canon = [c for c in available if c.id == "walking"]
        others = [c for c in available if c.id != "ybot_walking"]
        pool = canon or others or available
        return rng.choice(pool)
    return rng.choice(available)


def update_measured_speed(
    clip_id: str,
    speed_mps: float,
    *,
    catalog_path: Path | None = None,
) -> Path:
    """Write measured_speed_mps back into the catalog JSON."""
    path = Path(catalog_path) if catalog_path is not None else _DEFAULT_CATALOG
    data = load_catalog(path)
    clips = data.get("clips") or []
    found = False
    for spec in clips:
        if str(spec.get("id")) == clip_id:
            spec["measured_speed_mps"] = float(speed_mps)
            found = True
            break
    if not found:
        raise KeyError(f"clip id '{clip_id}' not in {path}")
    path.write_text(json.dumps(data, indent=2) + "\n")
    return path


def speed_sources(path: Path | None = None) -> dict[str, Any]:
    return dict(load_catalog(path).get("speed_sources") or {})
