"""Actor walk/run speed presets between Mixamo emotes.

Edit ``configs/actor_locomotion.json`` or pass ``--actor-locomotion`` /
``--walk-speed-mps`` on the house tour / Modal CLI.

Preset ``auto`` picks a random on-disk locomotion clip from
``configs/mixamo_catalog.json`` and uses measured/prior root-motion speed.
"""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping


_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_CONFIG = _ROOT / "configs" / "actor_locomotion.json"


@dataclass(frozen=True)
class LocomotionParams:
    name: str
    label: str
    walk_speed_mps: float
    emote_frames: tuple[int, int]
    walk_frames: tuple[int, int]
    min_walk_m: float = 0.85
    max_walk_m: float = 3.2
    loco_clip_id: str | None = None
    loco_fbx: str | None = None
    root_motion: bool = True
    brake_frames: int = 10

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _pair(value: Any, fallback: tuple[int, int]) -> tuple[int, int]:
    if isinstance(value, (list, tuple)) and len(value) >= 2:
        a, b = int(value[0]), int(value[1])
        return (min(a, b), max(a, b))
    return fallback


_BUILTIN: dict[str, Any] = {
    "default_preset": "auto",
    "presets": {
        "legacy": {
            "label": "Old default (often looks floaty / skating)",
            "walk_speed_mps": 0.55,
            "emote_frames": [28, 48],
            "walk_frames": [14, 30],
            "min_walk_m": 0.85,
            "max_walk_m": 3.2,
        },
        "stroll": {
            "label": "Slow indoor stroll",
            "walk_speed_mps": 0.75,
            "emote_frames": [32, 56],
            "walk_frames": [16, 36],
            "min_walk_m": 0.70,
            "max_walk_m": 2.8,
        },
        "casual": {
            "label": "In-place Walking gait ~1.15 m/s",
            "walk_speed_mps": 1.15,
            "emote_frames": [28, 48],
            "walk_frames": [12, 36],
            "min_walk_m": 0.85,
            "max_walk_m": 3.2,
            "loco_fbx": "Walking.fbx",
        },
        "brisk": {
            "label": "Brisk in-place walk",
            "walk_speed_mps": 1.25,
            "emote_frames": [24, 40],
            "walk_frames": [10, 28],
            "min_walk_m": 0.90,
            "max_walk_m": 3.5,
            "loco_fbx": "Walking.fbx",
        },
        "jog": {
            "label": "Jog — needs Jogging.fbx (root motion); falls back to Walking",
            "walk_speed_mps": 2.8,
            "emote_frames": [20, 36],
            "walk_frames": [8, 24],
            "min_walk_m": 1.0,
            "max_walk_m": 4.0,
            "loco_fbx": "Jogging.fbx",
            "loco_clip_id": "jogging",
        },
        "run": {
            "label": "Run — needs Running.fbx (root motion); falls back to Walking",
            "walk_speed_mps": 3.1,
            "emote_frames": [18, 32],
            "walk_frames": [8, 22],
            "min_walk_m": 1.2,
            "max_walk_m": 4.5,
            "loco_fbx": "Running.fbx",
            "loco_clip_id": "running",
        },
        "auto": {
            "label": "Random on-disk locomotion clip @ measured/prior speed",
            "walk_speed_mps": 1.15,
            "emote_frames": [28, 48],
            "walk_frames": [12, 36],
            "min_walk_m": 0.85,
            "max_walk_m": 3.5,
        },
    },
}


def load_locomotion_config(path: Path | None = None) -> dict[str, Any]:
    cfg_path = Path(path) if path is not None else _DEFAULT_CONFIG
    if not cfg_path.is_file():
        return json.loads(json.dumps(_BUILTIN))
    return json.loads(cfg_path.read_text())


def list_presets(path: Path | None = None) -> dict[str, LocomotionParams]:
    raw = load_locomotion_config(path)
    out: dict[str, LocomotionParams] = {}
    for name, spec in (raw.get("presets") or {}).items():
        if not isinstance(spec, Mapping):
            continue
        out[str(name)] = LocomotionParams(
            name=str(name),
            label=str(spec.get("label") or name),
            walk_speed_mps=float(spec.get("walk_speed_mps", 1.8)),
            emote_frames=_pair(spec.get("emote_frames"), (28, 48)),
            walk_frames=_pair(spec.get("walk_frames"), (12, 36)),
            min_walk_m=float(spec.get("min_walk_m", 0.85)),
            max_walk_m=float(spec.get("max_walk_m", 3.2)),
            loco_clip_id=(str(spec["loco_clip_id"]) if spec.get("loco_clip_id") else None),
            loco_fbx=(str(spec["loco_fbx"]) if spec.get("loco_fbx") else None),
            root_motion=bool(spec.get("root_motion", True)),
            brake_frames=int(spec.get("brake_frames", 10)),
        )
    return out


def resolve_locomotion(
    preset: str | None = None,
    *,
    walk_speed_mps: float | None = None,
    config_path: Path | None = None,
    mixamo_dir: Path | None = None,
    seed: int | None = None,
) -> LocomotionParams:
    """Resolve a preset, optionally overriding walk speed.

    ``auto`` (and missing jog/run FBX) consults the Mixamo catalog under
    ``mixamo_dir`` when provided.
    """
    raw = load_locomotion_config(config_path)
    presets = list_presets(config_path)
    name = (preset or raw.get("default_preset") or "auto").strip().lower()
    if name not in presets:
        known = ", ".join(sorted(presets)) or "(none)"
        raise KeyError(f"Unknown locomotion preset '{name}'. Choose one of: {known}")
    base = presets[name]

    loco_clip_id = base.loco_clip_id
    loco_fbx = base.loco_fbx
    speed = float(base.walk_speed_mps)
    label = base.label

    if mixamo_dir is not None:
        from lbmca.synth.mixamo_catalog import pick_locomotion_clip, list_clips

        rng = random.Random(int(seed) if seed is not None else 0)
        mixamo_dir = Path(mixamo_dir)
        if name == "auto":
            clip = pick_locomotion_clip(mixamo_dir, rng=rng)
            if clip is not None:
                loco_clip_id = clip.id
                loco_fbx = clip.fbx
                speed = float(clip.speed_mps)
                label = f"auto:{clip.id} @ {speed:.2f} m/s (root-motion project)"
        elif loco_fbx:
            fbx_path = mixamo_dir / loco_fbx
            if not fbx_path.is_file():
                # Fall back to Walking while keeping requested speed band
                for c in list_clips():
                    if c.id in ("walking", "ybot_walking") and c.resolve_path(mixamo_dir).is_file():
                        loco_clip_id = c.id
                        loco_fbx = c.fbx
                        label = f"{base.label} (fallback {c.fbx})"
                        break
            else:
                # Prefer catalog measured/prior for this fbx when present
                for c in list_clips():
                    if c.fbx == loco_fbx or c.id == loco_clip_id:
                        if walk_speed_mps is None:
                            speed = float(c.speed_mps)
                        loco_clip_id = c.id
                        break

    if walk_speed_mps is not None:
        speed = max(0.15, float(walk_speed_mps))
        label = f"{label} @ {speed:.2f} m/s"

    return LocomotionParams(
        name=name if name != "auto" else f"auto_{loco_clip_id or 'walk'}",
        label=label,
        walk_speed_mps=speed,
        emote_frames=base.emote_frames,
        walk_frames=base.walk_frames,
        min_walk_m=base.min_walk_m,
        max_walk_m=base.max_walk_m,
        loco_clip_id=loco_clip_id,
        loco_fbx=loco_fbx,
        root_motion=base.root_motion,
        brake_frames=base.brake_frames,
    )


def preview_walk(params: LocomotionParams, distance_m: float = 2.0, fps: float = 15.0) -> dict[str, float]:
    """How long a typical relocation takes at this preset (for tuning)."""
    dist = max(float(params.min_walk_m), min(float(distance_m), float(params.max_walk_m)))
    speed = max(1e-3, float(params.walk_speed_mps))
    natural_frames = int(dist / speed * float(fps))
    n_w = max(params.walk_frames[0], min(params.walk_frames[1], natural_frames))
    return {
        "distance_m": dist,
        "walk_speed_mps": speed,
        "fps": float(fps),
        "frames": float(n_w),
        "duration_s": float(n_w) / float(fps),
        "effective_mps": dist / max(1e-6, float(n_w) / float(fps)),
    }
