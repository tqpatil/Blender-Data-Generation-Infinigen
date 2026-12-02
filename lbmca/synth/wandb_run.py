"""Optional Weights & Biases logging for Inf1 datagen (no-op without API key)."""

from __future__ import annotations

import os
from typing import Any, Mapping


def _enabled() -> bool:
    return bool(os.environ.get("WANDB_API_KEY") or "").strip()


def init_run(
    *,
    project: str | None = None,
    config: Mapping[str, Any] | None = None,
    name: str | None = None,
) -> Any | None:
    if not _enabled():
        return None
    try:
        import wandb
    except ImportError:
        print("[wandb] WANDB_API_KEY set but wandb not installed — skip", flush=True)
        return None
    proj = project or os.environ.get("WANDB_PROJECT") or "blender-infinigen-datagen"
    return wandb.init(project=proj, config=dict(config or {}), name=name, reinit=True)


def log(run: Any | None, data: Mapping[str, Any], step: int | None = None) -> None:
    if run is None:
        return
    try:
        run.log(dict(data), step=step)
    except Exception as exc:
        print(f"[wandb] log failed: {exc}", flush=True)


def finish(run: Any | None) -> None:
    if run is None:
        return
    try:
        run.finish()
    except Exception as exc:
        print(f"[wandb] finish failed: {exc}", flush=True)
