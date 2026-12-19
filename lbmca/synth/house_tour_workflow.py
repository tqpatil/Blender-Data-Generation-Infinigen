"""Backend-neutral stage graph for one dataset item."""

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class StageRequest:
    key: str
    stage: str
    cpu: int
    gpu: int
    args: dict[str, Any]


def frame_shards(frames, shards):
    edges = [1 + (i * frames) // shards for i in range(shards + 1)]
    return [(lo, hi - 1) for lo, hi in zip(edges, edges[1:]) if lo < hi]


def cast_rejection(meta, config):
    from .house_tour_actor_visibility import visible_translation

    actors = meta.get("actors") or []
    quotas = meta.get("room_quotas") or {}
    if sum(quotas.values()) > 0 and not actors:
        return "no_validated_actors"
    if any(not a.get("validation", {}).get("ok") for a in actors):
        return "unvalidated_actor"
    if config["require_walker"] and not any(
        a.get("role") == "walker" and (a.get("walk", {}).get("moved_m") or 0) > 1.5
        and (a.get("walker_visible_frames") or 0) >= 48 for a in actors
    ):
        return "no_visible_walker"
    if config["require_transitions"] and not {"return", "onward"} <= {
        a.get("intent") for a in actors if a.get("role") == "translating_emoter"
        and visible_translation(a.get("visible_motion_frames_estimate", {}))
    }:
        return "missing_visible_transition"
    return None


def evaluate_item(config, identity, results, in_flight, *, scene_attempts=1):
    """Return ready requests and a terminal report, if any.

    ``results`` contains completed requests (including failures) by stable key.
    Never move to the next seed while any shard for the current seed is live.
    A new transient retry round uses new keys and the same scene/cast identity.
    """
    frames = config["frames"]
    resolution = tuple(config["resolution"])
    timing = config.get("camera_timing") or {}
    actors = config["with_mixamos"]
    failures = []
    for attempt in range(scene_attempts):
        for seed in identity["seed_candidates"]:
            common = dict(seed=seed, room_count=config["room_count"], frames=frames,
                          run_id=identity["run_id"])
            prefix = f"{identity['item_index']}/{attempt}/{seed}/"

            def job(stage, cpu, gpu=0, suffix="", **kwargs):
                return StageRequest(prefix + stage + suffix, stage, cpu, gpu, {**common, **kwargs})

            build = job("build", 4, resolution=resolution, cam_speed_lo=config["cam_speed_lo"],
                        cam_speed_hi=config["cam_speed_hi"], base_frames=timing.get("baseline_frames"),
                        camera_speed_scale=timing.get("requested_speed_scale"))
            stages = [[build]]
            if actors:
                options = ("max_actors", "max_per_room", "min_cam_dist", "max_cam_dist",
                           "asset_catalog", "mixamo_pool", "require_transitions")
                stages.append([job("inject", 4, actor_seed=seed, enable_walks=True,
                                   **{k: config[k] for k in options})])
            shard_dirname = "shards_mixamo" if actors else "shards"
            stages.append([
                job("render", 4, 1, f"-{lo}", frame_start=lo, frame_end=hi,
                    samples=config["samples"], resolution=resolution, device="CUDA",
                    blend_name="scene_mixamo.blend" if actors else "scene.blend", shard_dirname=shard_dirname)
                for lo, hi in frame_shards(frames, config["shards"])
            ])
            pack_opts = dict(fps=config["fps"], shard_dirname=shard_dirname, resolution=resolution)
            for start in range(0, frames, 120):
                stages.append([
                    job("mask", 2, suffix=f"-{lo}", start=lo, stop=min(lo + 30, frames), **pack_opts)
                    for lo in range(start, min(start + 120, frames), 30)
                ])
            stages.append([job("pack", 2, **pack_opts)])

            for wave in stages:
                completed = [(r, results.get(r.key)) for r in wave]
                errors = [value for _, value in completed if value is not None and not value.get("ok")]
                if (not errors and wave[0].stage == "inject" and completed[0][1] is not None
                        and not completed[0][1].get("cast_verified")):
                    error = cast_rejection(completed[0][1].get("inject") or {}, config)
                    if error:
                        errors.append({"error": error})
                if errors:
                    if any(r.key in in_flight for r, _ in completed):
                        return [], None
                    failures.append({"seed": seed, "stage": wave[0].stage,
                                     "error": errors[0].get("error") or errors[0].get("log_tail", "")[-1000:]})
                    break
                missing = [r for r, value in completed if value is None]
                if missing:
                    return [r for r in missing if r.key not in in_flight], None
            else:
                return [], {"status": "succeeded", "chosen_seed": seed, "stage_attempts": failures}
    return [], {"status": "failed", "error": "no_seed_completed", "stage_attempts": failures}
