"""Official Infinigen house_tour + random Mixamo inject (cam-path clearance).

  # Official Inf2 house_tour + Mixamos (random 4–6 rooms, clamp+OIDN):
  modal run --detach modal/modal_synth_infinigen_house_tour.py \\
    --seeds 101,103,107,109 --frames 1440 --samples 128 --room-count 6 \\
    --asset-catalog "$ASSETS/catalog.json" --mixamo-pool "$ASSETS/cache"

  # Empty-house tour only:
  modal run --detach modal/modal_synth_infinigen_house_tour.py \\
    --seeds 0 --frames 1440 --no-with-mixamos
"""

from __future__ import annotations

import json
import hashlib
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

import modal

VOLUME_NAME = os.environ.get("HOUSE_TOUR_VOLUME", "temp-data-volume")
VOLUME_MOUNT = "/mnt/temp-data-volume"
LBMCA_ROOT = f"{VOLUME_MOUNT}/LBMCA"
OUT_ROOT = f"{LBMCA_ROOT}/outputs/infinigen_house_tour"
REMOTE_EXAMPLES = "/opt/infinigen_examples"
REMOTE_LBMCA = "/workspace/LBMCA"
PROJECT_DIR = Path(__file__).resolve().parent.parent
INFINIGEN_PIN = "infinigen==2.0.0a5"
INFINIGEN_GIT = "https://github.com/princeton-vl/infinigen.git"
# Pin near the docs / house_tour example the user quoted.
INFINIGEN_REV = "53033dd55c7191cbc436be6ffbb63c026935a509"
IDLE = 60
GEN_CPU = 4
GEN_MEM_MB = 16384
GEN_TIMEOUT_SEC = 60 * 40
RENDER_GPU = "A10"
RENDER_SHARDS = 8
RENDER_TIMEOUT_SEC = 60 * 240
MASK_CHUNK_FRAMES = 30
MASK_WORKERS_PER_SCENE = 4
PIPELINE_VERSION = "room-orbit-flush-v4"

app = modal.App("lbmca-synth-infinigen-house-tour")
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=False)

_apt = [
    "git",
    "ca-certificates",
    "ffmpeg",
    "libgl1",
    "libglib2.0-0",
    "libgomp1",
    "libx11-6",
    "libxi6",
    "libxxf86vm1",
    "libxfixes3",
    "libxkbcommon0",
    "libsm6",
    "libxrender1",
    "libxext6",
    "libegl1",
    "wget",
    "xz-utils",
]
_clone_example = (
    "set -e; "
    f"git clone --filter=blob:none --sparse {INFINIGEN_GIT} /tmp/infinigen; "
    "cd /tmp/infinigen; "
    f"git checkout {INFINIGEN_REV}; "
    "git sparse-checkout set examples/house_tour; "
    f"mkdir -p {REMOTE_EXAMPLES}; "
    f"cp -a examples/house_tour {REMOTE_EXAMPLES}/; "
    "rm -rf /tmp/infinigen"
)

# pip bpy (via infinigen) — same path as Inf2 gen. Cycles can use CUDA on A10
# when OptiX/CUDA kernels are present; we fall back to CPU+OIDN if needed.
gen_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install(*_apt)
    .pip_install(INFINIGEN_PIN, "numpy", "pillow", "imageio", "imageio-ffmpeg", "torch")
    .run_commands(_clone_example)
    .add_local_dir(
        str(PROJECT_DIR / "lbmca"),
        remote_path=f"{REMOTE_LBMCA}/lbmca",
        ignore=["**/__pycache__", "**/*.pyc"],
    )
)

gpu_image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.2.0-runtime-ubuntu22.04",
        add_python="3.11",
    )
    .apt_install(*_apt)
    .pip_install(INFINIGEN_PIN, "numpy", "pillow", "imageio", "imageio-ffmpeg", "torch")
    .run_commands(_clone_example)
    .add_local_dir(
        str(PROJECT_DIR / "lbmca"),
        remote_path=f"{REMOTE_LBMCA}/lbmca",
        ignore=["**/__pycache__", "**/*.pyc"],
    )
)


def _scene_dir(seed: int, room_count: int, frames: int, run_id: str = "") -> Path:
    root = Path(OUT_ROOT)
    if run_id:
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,95}", run_id):
            raise ValueError(f"Bad run ID: {run_id!r}")
        root = root / "runs" / run_id
    return root / f"s{seed}_r{room_count}_f{frames}"


def _use_checkout():
    import sys

    if REMOTE_LBMCA not in sys.path:
        sys.path.insert(0, REMOTE_LBMCA)


def _identity(data: dict) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:20]


def _actor_revision() -> str:
    directory = Path(REMOTE_LBMCA) / "lbmca/synth"
    names = ("actor_transitions.py", "blender_actor_transitions.py", "house_tour_actor_visibility.py",
             "blender_inject_mixamos_house_tour.py", "mixamo_actor.py")
    digest = hashlib.sha256()
    for name in names:
        digest.update((directory / name).read_bytes())
    return digest.hexdigest()[:20]


@app.function(image=gen_image, volumes={VOLUME_MOUNT: volume}, timeout=600, memory=8192, cpu=2)
def inspect_doorway_faces(seed: int = 819204, room_count: int = 5, frames: int = 720):
    out = _scene_dir(seed, room_count, frames)
    subprocess.run(
        [
            "python", f"{REMOTE_LBMCA}/lbmca/synth/blender_two_face_doorways.py",
            "--blend", str(out / "scene_mixamo.blend"),
            "--layout", str(out / "doorways.json"), "--inspect",
        ],
        check=True,
    )


def _doorway_python():
    # Match the Infinigen renderer: bpy/procfunc teardown can segfault after
    # successful writes. Skip it only after the script has returned normally.
    return [
        "python", "-c",
        "import runpy, sys\n"
        "from procfunc.util.teardown import skip_teardown_on_exit\n"
        "sys.argv = sys.argv[1:]\n"
        "with skip_teardown_on_exit():\n"
        "    runpy.run_path(sys.argv[0], run_name='__main__')\n",
        f"{REMOTE_LBMCA}/lbmca/synth/blender_two_face_doorways.py",
    ]


def _two_face_command(blend: Path, layout: Path, camera: Path, stage: Path):
    return _doorway_python() + [
        "--blend", str(blend), "--layout", str(layout),
        "--rgb-dir", str(camera), "--out", str(stage),
    ]


@app.function(image=gen_image, volumes={VOLUME_MOUNT: volume}, timeout=1800, memory=8192, cpu=2)
def doorway_reference_trial(action: str = "tune", start: int = 0, trial: str = "",
                             mode: str = "two-face"):
    """Run the seed-specific benchmark without overwriting the previous pack."""
    if action == "fixture":
        subprocess.run(_doorway_python() + ["--fixture"], check=True)
        return
    if mode not in ("two-face", "flush-opening"):
        raise ValueError(f"Unknown doorway mask mode: {mode}")
    trial = trial or ("flush-opening-v3" if mode == "flush-opening" else "two-face-v1")
    if not trial.replace("-", "").isalnum():
        raise ValueError("Invalid trial name")
    volume.reload()
    out = _scene_dir(819204, 5, 720)
    work = out / trial
    meta = work / "doorway_mask_meta.json"
    expected_mode = "flush_opening" if mode == "flush-opening" else "two_face_room_entry"
    if meta.is_file() and json.loads(meta.read_text())["mode"] != expected_mode:
        raise ValueError(f"Trial {trial} already contains a different doorway mask mode")
    cmd = _two_face_command(out / "scene_mixamo.blend", out / "doorways.json", out / "Camera_mixamo", work)
    cmd += ["--action", action, "--mode", mode]
    if mode == "flush-opening":
        cmd += ["--camera-profile", "infinigen-cycles", "--calibration-shards", str(out / "shards_mixamo")]
    if action == "chunk":
        cmd += ["--start", str(start), "--stop", str(start + 90)]
    else:
        cmd += [
            "--reference", f"{REMOTE_LBMCA}/lbmca/synth/doorway_reference_s819204.json",
            "--baseline", str(out / ("two-face-v1/doorway_masks.pt" if mode == "flush-opening"
                                     else "doorway_masks_mixamo.pt")),
            "--split", "tune" if action == "tune" else "holdout",
        ]
        if mode == "flush-opening":
            cmd += ["--rgb-reference", f"{REMOTE_LBMCA}/lbmca/synth/doorway_rgb_reference_s819204.json"]
    rc = subprocess.run(cmd, check=False).returncode
    if action == "audit" and rc == 0:
        for checkpoint in work.glob("raw-*"):
            if checkpoint.is_dir() and not checkpoint.is_symlink():
                shutil.rmtree(checkpoint)
    volume.commit()
    if rc:
        raise RuntimeError(f"Doorway trial {action} failed ({rc})")


@app.local_entrypoint()
def repack_doorway_reference(trial: str = "", mode: str = "two-face"):
    """Produce all seed masks in independent chunks, then validate the final tensor."""
    jobs = [doorway_reference_trial.spawn("chunk", start, trial, mode) for start in range(0, 720, 90)]
    for job in jobs:
        job.get()
    doorway_reference_trial.remote("finalize", trial=trial, mode=mode)


@app.function(
    image=gen_image,
    volumes={VOLUME_MOUNT: volume},
    timeout=GEN_TIMEOUT_SEC,
    memory=GEN_MEM_MB,
    cpu=GEN_CPU,
    scaledown_window=IDLE,
)
def build_house_tour(
    seed: int,
    room_count: int = 5,
    frames: int = 48,
    resolution: tuple[int, int] = (640, 360),
    trajectory_seed: int | None = None,
    cam_speed_lo: float = 0.0,
    cam_speed_hi: float = 0.0,
    run_id: str = "",
    base_frames: int | None = None,
    camera_speed_scale: float | None = None,
) -> dict:
    _use_checkout()
    from lbmca.synth.house_tour_stages import build_house_tour as worker

    return worker(
        _stage_runtime(), seed, room_count, frames, resolution, trajectory_seed, cam_speed_lo, cam_speed_hi, run_id, base_frames, camera_speed_scale,
    )


@app.function(
    image=gen_image,
    volumes={VOLUME_MOUNT: volume},
    timeout=GEN_TIMEOUT_SEC,
    memory=GEN_MEM_MB,
    cpu=GEN_CPU,
    scaledown_window=IDLE,
)
def inject_mixamos(
    seed: int,
    room_count: int = 5,
    frames: int = 48,
    actor_seed: int | None = None,
    max_actors: int = 36,
    max_per_room: int = 6,
    min_cam_dist: float = 1.6,
    max_cam_dist: float = 2.8,
    enable_walks: bool = True,
    run_id: str = "",
    mixamo_pool: str = "",
    asset_catalog: str = "",
    require_transitions: bool = False,
) -> dict:
    _use_checkout()
    from lbmca.synth.house_tour_stages import inject_mixamos as worker

    return worker(
        _stage_runtime(), seed, room_count, frames, actor_seed, max_actors, max_per_room, min_cam_dist, max_cam_dist, enable_walks, run_id, mixamo_pool, asset_catalog, require_transitions,
    )


@app.function(
    image=gpu_image,
    gpu=RENDER_GPU,
    volumes={VOLUME_MOUNT: volume},
    timeout=RENDER_TIMEOUT_SEC,
    memory=32768,
    cpu=4,
    scaledown_window=IDLE,
)
def render_house_tour_shard(
    seed: int,
    room_count: int,
    frames: int,
    frame_start: int,
    frame_end: int,
    samples: int = 256,
    resolution: tuple[int, int] = (640, 360),
    device: str = "CPU",
    blend_name: str = "scene.blend",
    shard_dirname: str = "shards",
    run_id: str = "",
) -> dict:
    _use_checkout()
    from lbmca.synth.house_tour_stages import render_house_tour_shard as worker

    return worker(
        _stage_runtime(), seed, room_count, frames, frame_start, frame_end, samples, resolution, device, blend_name, shard_dirname, run_id,
    )


@app.function(
    image=gen_image,
    volumes={VOLUME_MOUNT: volume},
    timeout=60 * 45,
    memory=8192,
    cpu=2,
    scaledown_window=IDLE,
)
def render_flush_mask_chunk(cmd: list[str], start: int, stop: int, log_dir: str) -> None:
    _use_checkout()
    from lbmca.synth.house_tour_stages import render_flush_mask_chunk as worker

    return worker(_stage_runtime(), cmd, start, stop, log_dir)


@app.function(
    image=gen_image,
    volumes={VOLUME_MOUNT: volume},
    timeout=60 * 120,
    memory=8192,
    cpu=2,
    scaledown_window=IDLE,
)
def pack_house_tour_video(
    seed: int,
    room_count: int,
    frames: int,
    fps: int = 24,
    shard_dirname: str = "shards",
    resolution: tuple[int, int] = (1280, 720),
    run_id: str = "",
    keep_intermediates: bool = False,
    mask_workers: int = MASK_WORKERS_PER_SCENE,
) -> dict:
    """Legacy pilot wrapper; budgeted batches dispatch each mask stage directly."""
    _use_checkout()
    from lbmca.synth.house_tour_stages import finalize_package, prepare_mask_chunks

    runtime = _stage_runtime()
    if not 1 <= mask_workers <= 16:
        raise ValueError("standalone pilot mask concurrency must be in [1, 16]")
    chunks = prepare_mask_chunks(runtime, seed, room_count, frames, fps, shard_dirname, resolution, run_id)
    for start in range(0, len(chunks), mask_workers):
        jobs = [render_flush_mask_chunk.spawn(**chunk) for chunk in chunks[start:start + mask_workers]]
        for job in jobs:
            job.get()
    return finalize_package(runtime, seed, room_count, frames, fps, shard_dirname, resolution,
                            run_id, keep_intermediates)


@app.function(
    image=gen_image,
    volumes={VOLUME_MOUNT: volume},
    timeout=60 * 180,
    memory=8192,
    cpu=2,
    scaledown_window=IDLE,
)
def run_house_tour_pilot(
    seeds: list[int] | None = None,
    room_count: int = 5,
    frames: int = 48,
    samples: int = 256,
    resolution: tuple[int, int] = (1280, 720),
    max_build_attempts: int = 12,
    shards: int = RENDER_SHARDS,
    fps: int = 24,
    with_mixamos: bool = True,
    max_actors: int = 36,
    max_per_room: int = 6,
    min_cam_dist: float = 1.6,
    max_cam_dist: float = 2.8,
    reuse_existing_blend: bool = False,
    cam_speed_lo: float = 0.0,
    cam_speed_hi: float = 0.0,
    inject_only: bool = False,
    reuse_existing_mixamo: bool = False,
    require_walker: bool = False,
    require_transitions: bool = False,
    run_id: str = "",
    mixamo_pool: str = "",
    asset_catalog: str = "",
    keep_intermediates: bool = False,
    mask_workers: int = MASK_WORKERS_PER_SCENE,
    camera_speed_scale: float | None = None,
) -> dict:
    """Try seeds until one completes build (+ Mixamo) + shard-render + pack."""
    if not 1 <= mask_workers <= 16:
        raise ValueError("standalone pilot mask concurrency must be in [1, 16]")
    if with_mixamos and not (asset_catalog and mixamo_pool):
        raise ValueError("Actor tours need --asset-catalog and --mixamo-pool; see docs/house_tour_dataset.md")
    base_frames = frames
    requested_timing = None
    if camera_speed_scale is not None:
        _use_checkout()
        from lbmca.synth.house_tour_timing import camera_timing

        requested_timing = camera_timing(base_frames, camera_speed_scale)
        frames = requested_timing["output_frames"]
    seeds = [int(s) for s in (seeds or [0, 1, 2, 3, 5, 7, 11, 13, 17, 19, 23, 29])]
    shards = max(1, min(int(shards), 16))
    attempts = []
    volume.reload()
    if not run_id:
        run_id = "pilot-" + _identity({
            "pipeline": PIPELINE_VERSION, "size": resolution, "fps": fps, "samples": samples,
            "shards": shards, "with_mixamos": with_mixamos, "max_actors": max_actors,
            "max_per_room": max_per_room, "distance": [min_cam_dist, max_cam_dist],
            "speed": [cam_speed_lo, cam_speed_hi], "assets": [mixamo_pool, asset_catalog],
            "require": [require_walker, require_transitions], "keep_intermediates": keep_intermediates,
            **({"camera_timing": requested_timing} if requested_timing else {}),
        })

    # Contiguous shard ranges over [1, frames]
    n = int(frames)
    edges = [1 + (i * n) // shards for i in range(shards)] + [n + 1]
    ranges = []
    for a, b in zip(edges, edges[1:]):
        if a < b:
            ranges.append((a, b - 1))

    for seed in seeds[: max(1, int(max_build_attempts))]:
        volume.reload()
        scene_dir = _scene_dir(seed, room_count, frames, run_id)
        blend_name = "scene_mixamo.blend" if with_mixamos else "scene.blend"
        shard_dirname = "shards_mixamo" if with_mixamos else "shards"
        if not inject_only and (scene_dir / "dataset/scene_manifest.json").is_file():
            saved = pack_house_tour_video.remote(
                seed, room_count, frames, fps, shard_dirname, resolution, run_id, keep_intermediates, mask_workers,
            )
            return {"ok": True, "pack": saved, "build": {"seed": seed, "reused": True},
                    "volume_path": str(scene_dir), "pipeline_version": PIPELINE_VERSION, "attempts": attempts}
        existing = scene_dir / "scene.blend"
        if (reuse_existing_blend and existing.is_file() and (scene_dir / "camera_segments.json").is_file()
                and (scene_dir / "build_meta.json").is_file()
                and (build_meta := json.loads((scene_dir / "build_meta.json").read_text())).get("ok")
                and build_meta.get("camera_timing") == requested_timing):
            built = {
                "ok": True,
                "seed": seed,
                "blend": str(existing),
                "bytes": existing.stat().st_size,
                "elapsed_sec": 0.0,
                "reused": True,
            }
            print(f"[pilot] reusing existing blend seed={seed}", flush=True)
        else:
            try:
                built = build_house_tour.remote(
                    seed=seed,
                    room_count=room_count,
                    frames=frames,
                    resolution=resolution,
                    cam_speed_lo=cam_speed_lo,
                    cam_speed_hi=cam_speed_hi,
                    run_id=run_id,
                    base_frames=base_frames,
                    camera_speed_scale=camera_speed_scale,
                )
            except Exception as e:
                built = {"ok": False, "seed": seed, "error": str(e)}
        attempts.append(
            {
                k: built.get(k)
                for k in ("ok", "rejected", "seed", "elapsed_sec", "rc", "error", "reused")
            }
        )
        if not built.get("ok"):
            print(f"[pilot] seed={seed} build failed/rejected — trying next", flush=True)
            continue

        inject_meta = None
        if with_mixamos:
            volume.reload()
            existing_mixamo = scene_dir / "scene_mixamo.blend"
            existing_inject = scene_dir / "inject_meta.json"
            saved_actor_run = scene_dir / "inject_run_meta.json"
            if (reuse_existing_mixamo and existing_mixamo.is_file() and existing_inject.is_file()
                    and saved_actor_run.is_file()
                    and (prior_actor_run := json.loads(saved_actor_run.read_text())).get("ok") is True
                    and prior_actor_run.get("actor_revision") == _actor_revision()):
                saved_meta = json.loads(existing_inject.read_text())
                actors = saved_meta.get("actors") or []
                validated = bool(actors) and all(
                    bool((a.get("validation") or {}).get("ok")) for a in actors
                )
                if not validated:
                    print(
                        f"[pilot] seed={seed} reused Mixamo not validated — trying next",
                        flush=True,
                    )
                    continue
                inject_meta = {
                    "ok": True,
                    "blend": str(existing_mixamo),
                    "bytes": existing_mixamo.stat().st_size,
                    "elapsed_sec": 0.0,
                    "reused": True,
                    "inject": saved_meta,
                }
                print(
                    f"[pilot] reusing validated Mixamo blend actors={len(actors)}",
                    flush=True,
                )
            else:
                inject_meta = inject_mixamos.remote(
                    seed=seed,
                    room_count=room_count,
                    frames=frames,
                    actor_seed=seed,
                    max_actors=max_actors,
                    max_per_room=max_per_room,
                    min_cam_dist=min_cam_dist,
                    max_cam_dist=max_cam_dist,
                    enable_walks=True,
                    run_id=run_id,
                    mixamo_pool=mixamo_pool,
                    asset_catalog=asset_catalog,
                    require_transitions=require_transitions,
                )
            attempts[-1]["inject_ok"] = bool(inject_meta.get("ok"))
            if not inject_meta.get("ok"):
                attempts[-1]["inject_error"] = inject_meta.get("log_tail", "")[-1200:]
                print(f"[pilot] seed={seed} inject failed — trying next", flush=True)
                continue
            inj = inject_meta.get("inject") or {}
            quotas = inj.get("room_quotas") or {}
            n_placed = int(inj.get("n_placed") or 0)
            quota_sum = int(sum(int(v) for v in quotas.values())) if quotas else 0
            attempts[-1]["actors_placed"] = n_placed
            attempts[-1]["actors_requested"] = quota_sum
            # If rooms asked for actors but none survived validation, keep searching.
            if quota_sum > 0 and n_placed <= 0:
                print(
                    f"[pilot] seed={seed} inject placed 0/{quota_sum} quota — trying next",
                    flush=True,
                )
                continue
            if require_transitions:
                _use_checkout()
                from lbmca.synth.house_tour_actor_visibility import visible_translation

                intents = set()
                for actor in inj.get("actors") or []:
                    if actor.get("role") != "translating_emoter" or not actor.get("validation", {}).get("ok"):
                        continue
                    if visible_translation(actor.get("visible_motion_frames_estimate", {})):
                        intents.add(actor.get("intent"))
                if not {"return", "onward"} <= intents:
                    attempts[-1]["missing_transitions"] = sorted({"return", "onward"} - intents)
                    print(f"[pilot] seed={seed} did not show both translating intents: {sorted(intents)}", flush=True)
                    continue
            if require_walker:
                actors = inj.get("actors") or []
                has_walker = any(
                    a.get("role") == "walker"
                    and float(((a.get("walk") or {}).get("moved_m") or 0.0)) > 1.5
                    and int(a.get("walker_visible_frames") or 0) >= 48
                    for a in actors
                )
                if not has_walker:
                    print(
                        f"[pilot] seed={seed} no visible translating walker (>=48 frames) — trying next",
                        flush=True,
                    )
                    continue
            if inject_only:
                out = {
                    "ok": True,
                    "inject_only": True,
                    "build": built,
                    "inject": inject_meta,
                    "attempts": attempts,
                    "volume_path": str(scene_dir),
                }
                print(json.dumps(out, indent=2, default=str)[:12000], flush=True)
                return out

        print(
            f"[pilot] rendering seed={seed} blend={blend_name} shards={ranges} on {RENDER_GPU} CUDA",
            flush=True,
        )
        handles = [
            render_house_tour_shard.spawn(
                seed=seed,
                room_count=room_count,
                frames=frames,
                frame_start=a,
                frame_end=b,
                samples=samples,
                resolution=resolution,
                device="CUDA",
                blend_name=blend_name,
                shard_dirname=shard_dirname,
                run_id=run_id,
            )
            for a, b in ranges
        ]
        shard_metas = []
        for (start, stop), handle in zip(ranges, handles, strict=True):
            try:
                shard_metas.append(handle.get())
            except Exception as exc:
                shard_metas.append({"ok": False, "frame_start": start, "frame_end": stop, "error": str(exc)[:1000]})
        if not all(m.get("ok") for m in shard_metas):
            print(f"[pilot] seed={seed} shard render failed — trying next", flush=True)
            attempts[-1]["render_ok"] = False
            attempts[-1]["failed_shards"] = [
                {"start": m["frame_start"], "end": m["frame_end"], "error": m.get("error")
                 or m.get("validation_error") or f"renderer exited with {m.get('rc')}"}
                for m in shard_metas if not m.get("ok")
            ]
            continue

        try:
            packed = pack_house_tour_video.remote(
                seed=seed, room_count=room_count, frames=frames, fps=fps, shard_dirname=shard_dirname,
                resolution=resolution, run_id=run_id, keep_intermediates=keep_intermediates,
                mask_workers=mask_workers,
            )
        except Exception as exc:
            attempts[-1]["pack_error"] = str(exc)
            print(f"[pilot] seed={seed} pack failed: {exc}", flush=True)
            continue
        out = {
            "ok": bool(packed.get("ok")),
            "with_mixamos": bool(with_mixamos),
            "pipeline_version": PIPELINE_VERSION,
            "build": {
                k: built.get(k)
                for k in ("seed", "trajectory_seed", "blend", "elapsed_sec", "bytes", "reused")
            },
            "inject": None
            if inject_meta is None
            else {
                k: inject_meta.get(k)
                for k in ("ok", "blend", "bytes", "elapsed_sec", "inject")
            },
            "shards": [
                {
                    k: m.get(k)
                    for k in ("ok", "frame_start", "frame_end", "n_png", "elapsed_sec", "device")
                }
                for m in shard_metas
            ],
            "pack": packed,
            "attempts": attempts,
            "volume_path": str(scene_dir),
        }
        print(json.dumps(out, indent=2, default=str)[:12000], flush=True)
        return out

    out = {
        "ok": False,
        "error": "no_seed_completed",
        "pipeline_version": PIPELINE_VERSION,
        "attempts": attempts,
    }
    print(json.dumps(out, indent=2), flush=True)
    return out


@app.local_entrypoint()
def pilot_acceptance(
    run_id: str,
    seeds: str = "819204,819205",
    frames: int = 480,
    samples: int = 64,
    shards: int = 8,
    with_mixamos: bool = True,
    require_transitions: bool = True,
    asset_catalog: str = "",
    mixamo_pool: str = "",
    inject_only: bool = False,
) -> None:
    """Run a bounded native-resolution acceptance scene and wait for its result."""
    result = run_house_tour_pilot.remote(
        seeds=[int(seed) for seed in seeds.split(",")], frames=frames, samples=samples, shards=shards,
        resolution=(1280, 720), fps=24, with_mixamos=with_mixamos, inject_only=inject_only,
        require_transitions=with_mixamos and require_transitions, reuse_existing_blend=True,
        reuse_existing_mixamo=True, keep_intermediates=True, run_id=run_id,
        asset_catalog=asset_catalog, mixamo_pool=mixamo_pool,
    )
    print(json.dumps(result, indent=2), flush=True)
    if not result.get("ok"):
        raise SystemExit(1)


@app.function(
    image=gen_image,
    volumes={VOLUME_MOUNT: volume},
    timeout=24 * 60 * 60,
    memory=8192,
    cpu=2,
    scaledown_window=IDLE,
    max_containers=8,
)
def run_house_tour_batch(
    *,
    batch_name: str,
    count: int,
    start_seed: int,
    partition_index: int = 0,
    partition_size: int = 16,
    partition_time_minutes: int = 720,
    scene_attempts: int = 2,
    room_count: int = 5,
    frames: int = 1440,
    samples: int = 256,
    resolution: tuple[int, int] = (1280, 720),
    shards: int = 8,
    fps: int = 24,
    with_mixamos: bool = True,
    require_walker: bool = False,
    max_actors: int = 36,
    max_per_room: int = 6,
    min_cam_dist: float = 1.6,
    max_cam_dist: float = 2.8,
    cam_speed_lo: float = 0.0,
    cam_speed_hi: float = 0.0,
    asset_catalog: str = "",
    mixamo_pool: str = "",
    catalog_sha256: str = "",
    require_transitions: bool = False,
    camera_speed_scale: float | None = None,
) -> dict:
    """Run one bounded partition; publish success only from a validated package."""
    _use_checkout()
    from lbmca.synth.house_tour_batch import (
        atomic_json, batch_key, file_sha256, item_identity, make_batch, partition_bounds, partition_report,
        partition_report_path, read_partition_report, resumable_pilot_call, scene_expectation,
        validate_scene_package,
    )

    if not 1 <= partition_time_minutes <= 23 * 60 or not 1 <= scene_attempts <= 4:
        raise ValueError("use 1–1380 partition minutes and 1–4 scene attempts")
    batch = make_batch(
        name=batch_name, count=count, start_seed=start_seed, partition_size=partition_size,
        room_count=room_count, frames=frames, samples=samples, resolution=resolution,
        shards=shards, fps=fps, with_mixamos=with_mixamos, require_walker=require_walker,
        max_actors=max_actors, max_per_room=max_per_room, min_cam_dist=min_cam_dist,
        max_cam_dist=max_cam_dist, cam_speed_lo=cam_speed_lo, cam_speed_hi=cam_speed_hi,
        asset_catalog=asset_catalog, mixamo_pool=mixamo_pool, catalog_sha256=catalog_sha256,
        require_transitions=require_transitions,
        camera_speed_scale=camera_speed_scale,
    )
    if batch["pipeline_version"] != PIPELINE_VERSION:
        raise RuntimeError("batch fingerprint pipeline version must match the renderer")
    base_frames, frames = frames, batch["scene_config"]["frames"]
    indices = partition_bounds(batch, partition_index)
    report_path = Path(OUT_ROOT) / partition_report_path(batch, partition_index)
    deadline = time.monotonic() + 60 * partition_time_minutes

    # A conditional put elects one controller per partition. A completed owner
    # has an immutable successor slot, so a cancelled controller cannot leave a
    # permanent lock or race other resumptions to delete somebody else's lock.
    owners = modal.Dict.from_name("lbmca-house-tour-partition-owners", create_if_missing=True)
    this_call = modal.current_function_call_id()
    base_key = f"{VOLUME_NAME}/{batch_key(batch)}/{partition_index}"
    owner_key = base_key
    while not owners.put(owner_key, this_call, skip_if_exists=True):
        previous = owners.get(owner_key)
        if not previous:
            owner_key = base_key
            continue
        if previous == this_call:
            break
        try:
            modal.FunctionCall.from_id(previous).get(timeout=0)
        except (TimeoutError, modal.exception.TimeoutError) as exc:
            if type(exc) in (TimeoutError, modal.exception.TimeoutError):
                result = {"ok": False, "stop_reason": "partition_already_running", "owner_call_id": previous}
                print(json.dumps(result), flush=True)
                return result
        except modal.exception.Error as exc:
            if not isinstance(exc, (modal.exception.RemoteError, modal.exception.NotFoundError,
                                    modal.exception.DeserializationError)):
                # Unknown control-plane state is not evidence that the old writer exited.
                raise
        except Exception:
            # A previously cancelled, expired or failed call has no live writer.
            pass
        owner_key = f"{base_key}/{previous}"

    volume.reload()
    rows = (read_partition_report(report_path, batch, partition_index)["items"]
            if report_path.exists() else {})

    def save(reason: str, item: dict | None = None) -> dict:
        report = partition_report(batch, partition_index, rows, stop_reason=reason)
        atomic_json(report_path, report)
        volume.commit()
        if item is not None:
            print(json.dumps(item, sort_keys=True), flush=True)
        return report

    def find_package(identity: dict, prior: dict, result: dict | None = None):
        result = result or {}
        preferred = [(result.get("build") or {}).get("seed"), prior.get("chosen_seed")]
        candidates = list(dict.fromkeys(preferred + identity["seed_candidates"]))
        for seed in candidates:
            if seed not in identity["seed_candidates"]:
                continue
            dataset = _scene_dir(seed, room_count, frames, identity["run_id"]) / "dataset"
            try:
                validate_scene_package(dataset, **scene_expectation(batch, identity, seed))
            except (OSError, ValueError):
                continue
            return seed, dataset
        return None

    def succeeded(identity: dict, package: tuple, attempts: int) -> dict:
        seed, dataset = package
        return {
            **identity, "status": "succeeded", "chosen_seed": seed, "attempts": attempts,
            "volume_path": dataset.relative_to(VOLUME_MOUNT).as_posix(), "updated_at": time.time(),
        }

    def finished(reason: str) -> dict:
        report = save(reason)
        output = {key: value for key, value in report.items() if key != "items"}
        print(json.dumps(output, sort_keys=True), flush=True)
        return output

    asset_error_cache = None

    def asset_error():
        nonlocal asset_error_cache
        if not with_mixamos:
            return ""
        if asset_error_cache is None:
            try:
                if not Path(mixamo_pool).is_dir():
                    raise ValueError(f"asset pool is unavailable: {mixamo_pool}")
                if file_sha256(Path(asset_catalog)) != catalog_sha256:
                    raise ValueError("pinned asset catalog SHA-256 does not match")
                asset_error_cache = ""
            except (OSError, ValueError) as exc:
                asset_error_cache = f"{type(exc).__name__}: {exc}"
        return asset_error_cache

    for index in indices:
        if deadline - time.monotonic() < 5:
            return finished("time_budget")
        key = str(index)
        identity = item_identity(batch, index)
        prior = rows.get(key, {})
        attempts = int(prior.get("attempts", 0))
        existing = find_package(identity, prior)
        if existing:
            row = succeeded(identity, existing, attempts)
            if prior.get("status") != "succeeded" or any(
                row[field] != prior.get(field) for field in ("volume_path", "chosen_seed")
            ):
                rows[key] = row
                save("processing", row)
            continue

        # A previous partition may have timed out or been interrupted while the
        # detached pilot was active. Watch that call before launching a replacement.
        pilot_call_id = resumable_pilot_call(prior)
        for attempt in range(scene_attempts):
            if deadline - time.monotonic() < 5:
                return finished("time_budget")
            if not pilot_call_id and (preflight_error := asset_error()):
                rows[key] = {
                    **identity, "status": "failed", "attempts": attempts, "error": preflight_error,
                    "updated_at": time.time(),
                }
                save("processing", rows[key])
                break
            result, error, call = {}, None, None
            try:
                if pilot_call_id:
                    call = modal.FunctionCall.from_id(pilot_call_id)
                else:
                    attempts += 1
                    call = run_house_tour_pilot.spawn(
                        seeds=identity["seed_candidates"], run_id=identity["run_id"],
                        room_count=room_count, frames=base_frames, samples=samples, resolution=resolution,
                        max_build_attempts=len(identity["seed_candidates"]), shards=shards, fps=fps,
                        with_mixamos=with_mixamos, require_walker=require_walker,
                        max_actors=max_actors, max_per_room=max_per_room,
                        min_cam_dist=min_cam_dist, max_cam_dist=max_cam_dist,
                        cam_speed_lo=cam_speed_lo, cam_speed_hi=cam_speed_hi,
                        reuse_existing_blend=True, reuse_existing_mixamo=True,
                        require_transitions=require_transitions, asset_catalog=asset_catalog,
                        mixamo_pool=mixamo_pool,
                        camera_speed_scale=camera_speed_scale,
                    )
                    pilot_call_id = call.object_id
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"[:1000]
            if call:
                if rows.get(key, {}).get("pilot_call_id") != pilot_call_id:
                    rows[key] = {
                        **identity, "status": "running", "attempts": attempts,
                        "pilot_call_id": pilot_call_id, "updated_at": time.time(),
                    }
                    save("processing", rows[key])
                try:
                    result = call.get(timeout=max(0, deadline - time.monotonic() - 3))
                except (TimeoutError, modal.exception.TimeoutError) as exc:
                    if type(exc) in (TimeoutError, modal.exception.TimeoutError):
                        # The pilot has its own hard timeout; retaining its ID
                        # lets a follow-up controller reattach immediately. SDK
                        # releases can raise either local-wait timeout type.
                        return finished("time_budget")
                    error = f"{type(exc).__name__}: {exc}"[:1000]
                except modal.exception.Error as exc:
                    if not isinstance(exc, (modal.exception.RemoteError, modal.exception.NotFoundError,
                                            modal.exception.DeserializationError)):
                        # Preserve the checkpoint when the call's status is unknown.
                        raise
                    error = f"{type(exc).__name__}: {exc}"[:1000]
                except Exception as exc:
                    error = f"{type(exc).__name__}: {exc}"[:1000]
            volume.reload()
            package = find_package(identity, prior, result)
            if package:
                rows[key] = succeeded(identity, package, attempts)
                save("processing", rows[key])
                break

            rows[key] = {
                **identity, "status": "failed", "attempts": attempts,
                "last_pilot_call_id": pilot_call_id,
                "error": error or result.get("error") or "no_valid_scene_package",
                "stage_attempts": result.get("attempts", []),
                "updated_at": time.time(),
            }
            save("processing", rows[key])
            pilot_call_id = None
            if result.get("retryable") is False:
                break
            if attempt + 1 < scene_attempts and deadline - time.monotonic() >= 10:
                time.sleep(2**attempt)

    return finished("partition_finished")


@app.function(image=gen_image, timeout=24 * 60 * 60, memory=2048, cpu=1)
def supervise_house_tour_partitions(indices: list[int], arguments: dict) -> dict:
    """Keep all controllers alive under one detached Modal invocation."""
    jobs = [(i, run_house_tour_batch.spawn(partition_index=i, **arguments)) for i in indices]
    results = {}
    for index, call in jobs:
        print(json.dumps({"partition": index, "call_id": call.object_id}), flush=True)
    for index, call in jobs:
        try:
            results[index] = call.get()
        except Exception as exc:
            results[index] = {"ok": False, "error": str(exc)}
    return {"ok": all(result.get("ok") for result in results.values()), "partitions": results}


def _stage_runtime():
    _use_checkout()
    from lbmca.synth.house_tour_stages import StageRuntime

    return StageRuntime(Path(REMOTE_LBMCA), Path(OUT_ROOT), Path(REMOTE_EXAMPLES),
                        reload=volume.reload, commit=volume.commit)


def _budget_stage(ticket, claim_dict, stage, args):
    claims = modal.Dict.from_name(claim_dict)
    owner = modal.current_function_call_id()
    if not claims.put(ticket, owner, skip_if_exists=True) and claims.get(ticket) != owner:
        # A recovered controller closed this launch-intent before this
        # unrecorded child started. It cannot touch the scene workspace.
        return {"ok": False, "retryable": True, "error": "stage launch superseded before worker claim"}
    _use_checkout()
    from lbmca.synth.house_tour_stage_dispatch import execute_stage

    try:
        started = time.monotonic()
        result = execute_stage(stage, args, _stage_runtime())
        print(json.dumps({"ticket": ticket, "stage": stage, "elapsed_sec": time.monotonic() - started,
                          "ok": result.get("ok")}), flush=True)
        return result
    except Exception as exc:
        import traceback

        traceback.print_exc()
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"[-2000:]}


@app.function(image=gen_image, volumes={VOLUME_MOUNT: volume}, cpu=4, memory=GEN_MEM_MB,
              timeout=GEN_TIMEOUT_SEC, scaledown_window=IDLE)
def budget_cpu_stage(ticket: str, claim_dict: str, stage: str, args: dict) -> dict:
    return _budget_stage(ticket, claim_dict, stage, args)


@app.function(image=gpu_image, volumes={VOLUME_MOUNT: volume}, cpu=4, memory=32768, gpu=RENDER_GPU,
              timeout=RENDER_TIMEOUT_SEC, scaledown_window=IDLE)
def budget_gpu_stage(ticket: str, claim_dict: str, stage: str, args: dict) -> dict:
    return _budget_stage(ticket, claim_dict, stage, args)


@app.function(image=gen_image, volumes={VOLUME_MOUNT: volume}, cpu=2, memory=8192,
              timeout=RENDER_TIMEOUT_SEC, scaledown_window=IDLE)
def budget_package_stage(ticket: str, claim_dict: str, stage: str, args: dict) -> dict:
    return _budget_stage(ticket, claim_dict, stage, args)


def _modal_call_result(handle):
    """Return no result on a caller-side wait timeout, not a worker failure."""
    try:
        return modal.FunctionCall.from_id(handle).get(timeout=0)
    except modal.exception.FunctionTimeoutError as exc:
        return {"ok": False, "retryable": True, "error": f"worker timed out: {exc}"}
    except (TimeoutError, modal.exception.TimeoutError):
        return None
    except (modal.exception.RemoteError, modal.exception.NotFoundError, modal.exception.OutputExpiredError,
            modal.exception.DeserializationError) as exc:
        return {"ok": False, "retryable": True, "error": f"terminal Modal call: {type(exc).__name__}: {exc}"}


class _ModalStages:
    def __init__(self, claim_name):
        self.claim_name = claim_name
        self.claims = modal.Dict.from_name(claim_name, create_if_missing=True)
        self.claims.hydrate()

    def launch(self, request, ticket):
        worker = {"build": budget_cpu_stage, "inject": budget_cpu_stage, "render": budget_gpu_stage,
                  "mask": budget_package_stage, "pack": budget_package_stage}[request.stage]
        return worker.spawn(ticket, self.claim_name, request.stage, request.args).object_id

    def poll(self, ticket, handle):
        if handle is None:
            if self.claims.put(ticket, "closed", skip_if_exists=True):
                return {"ok": False, "retryable": True, "error": "launch interrupted before worker claim"}
            handle = self.claims.get(ticket)
            if handle == "closed":
                return {"ok": False, "retryable": True, "error": "launch interrupted before worker claim"}
            if handle is None:
                return None
        return _modal_call_result(handle)


@app.function(image=gen_image, volumes={VOLUME_MOUNT: volume}, timeout=24 * 60 * 60, memory=2048, cpu=1)
def run_budgeted_house_tours(
    batch: dict, partitions: list[int], cpu_budget: int, gpu_budget: int,
    max_active_scenes: int, min_free_gib: float, scratch_budget_gib: float,
    partition_time_minutes: int, scene_attempts: int,
) -> dict:
    """One budget owner per volume/batch, irrespective of selected partitions."""
    _use_checkout()
    from lbmca.synth.house_tour_batch import batch_key, fingerprint
    from lbmca.synth.house_tour_stage_dispatch import Limits, check_assets, run_budgeted

    owners = modal.Dict.from_name("lbmca-house-tour-budget-owners", create_if_missing=True)
    current = modal.current_function_call_id()
    scope = f"{VOLUME_NAME}/{batch_key(batch)}"
    key = scope
    while not owners.put(key, current, skip_if_exists=True):
        previous = owners.get(key)
        if previous == current:
            break
        if not previous or _modal_call_result(previous) is None:
            return {"ok": False, "stop_reason": "batch_already_running", "owner_call_id": previous}
        key = f"{scope}/{previous}"

    volume.reload()
    check_assets(batch["scene_config"])
    suffix = fingerprint(scope)[:24]
    journal = modal.Dict.from_name(f"lbmca-ht-journal-{suffix}", create_if_missing=True)
    root = Path(OUT_ROOT)
    root.mkdir(parents=True, exist_ok=True)
    result = run_budgeted(
        batch, partitions, output_root=root,
        limits=Limits(cpu_budget, gpu_budget, max_active_scenes, int(scratch_budget_gib * (1 << 30)), 1),
        controller=_ModalStages(f"lbmca-ht-claims-{suffix}"), journal=journal, backend="modal",
        scene_attempts=scene_attempts, timeout=partition_time_minutes * 60, poll_interval=5,
        min_free_bytes=int(min_free_gib * (1 << 30)), reload=volume.reload, flush=volume.commit,
    )
    print(json.dumps(result, sort_keys=True), flush=True)
    return result


@app.local_entrypoint()
def main(
    seeds: str = "0,1,2,3,5,7,11",
    room_count: int = 5,
    frames: int = 1440,
    samples: int = 256,
    res_x: int = 1280,
    res_y: int = 720,
    shards: int = RENDER_SHARDS,
    fps: int = 24,
    max_build_attempts: int = 12,
    with_mixamos: bool = True,
    max_actors: int = 36,
    max_per_room: int = 6,
    min_cam_dist: float = 1.6,
    max_cam_dist: float = 2.8,
    reuse_existing_blend: bool = False,
    cam_speed_lo: float = 0.0,
    cam_speed_hi: float = 0.0,
    inject_only: bool = False,
    reuse_existing_mixamo: bool = False,
    require_walker: bool = False,
    batch_count: int = 0,
    batch_start_seed: int = 20261206,
    batch_name: str = "",
    partition_index: int = 0,
    partition_size: int = 16,
    submit_partitions: int = 1,
    partition_time_minutes: int = 720,
    scene_attempts: int = 2,
    asset_catalog: str = "",
    mixamo_pool: str = "",
    catalog_sha256: str = "",
    run_id: str = "",
    require_transitions: bool = False,
    keep_intermediates: bool = False,
    camera_speed_scale: float = 0.0,
    cpu_budget: int = 0,
    gpu_budget: int = 8,
    max_active_scenes: int = 32,
    min_free_gib: float = 20,
    scratch_budget_gib: float = 256,
):
    if (require_walker or require_transitions) and not with_mixamos:
        raise ValueError("Mixamo requirements cannot be used with --no-with-mixamos")
    if int(batch_count) < 0:
        raise ValueError("--batch-count must be nonnegative")
    if int(batch_count) > 0:
        import sys

        sys.path.insert(0, str(PROJECT_DIR))
        from lbmca.synth.house_tour_batch import (
            MAX_PARTITIONS_PER_SUBMISSION, batch_key, make_batch, partition_bounds, partition_count,
        )

        if run_id or inject_only or reuse_existing_blend or reuse_existing_mixamo or keep_intermediates:
            raise ValueError("batch mode manages its own run IDs and validated stage reuse; inject-only is pilot-only")
        if cpu_budget and not camera_speed_scale:
            raise ValueError("legacy batches must resume with their original partition controller")
        if camera_speed_scale and not cpu_budget:
            cpu_budget = 36
        if not cpu_budget and not 1 <= submit_partitions <= MAX_PARTITIONS_PER_SUBMISSION:
            raise ValueError(f"--submit-partitions must be in [1, {MAX_PARTITIONS_PER_SUBMISSION}]")
        if not 1 <= partition_time_minutes <= 23 * 60 or not 1 <= scene_attempts <= 4:
            raise ValueError("use 1–1380 partition minutes and 1–4 scene attempts")
        batch_args = dict(
            batch_name=batch_name or f"house_tours_{batch_start_seed}",
            count=int(batch_count),
            start_seed=int(batch_start_seed),
            partition_size=partition_size,
            room_count=room_count,
            frames=frames,
            samples=samples,
            resolution=(res_x, res_y),
            shards=shards,
            fps=fps,
            with_mixamos=with_mixamos,
            require_walker=require_walker,
            max_actors=max_actors,
            max_per_room=max_per_room,
            min_cam_dist=min_cam_dist,
            max_cam_dist=max_cam_dist,
            cam_speed_lo=cam_speed_lo,
            cam_speed_hi=cam_speed_hi,
            asset_catalog=asset_catalog, mixamo_pool=mixamo_pool, catalog_sha256=catalog_sha256,
            require_transitions=require_transitions,
            camera_speed_scale=camera_speed_scale or None,
        )
        batch = make_batch(name=batch_args["batch_name"], **{
            k: v for k, v in batch_args.items() if k != "batch_name"
        })
        partitions = range(partition_index, partition_index + submit_partitions)
        # Validate all requested partitions before spawning any work.
        bounds = [partition_bounds(batch, i) for i in partitions]
        if cpu_budget:
            call = run_budgeted_house_tours.spawn(batch, list(partitions), cpu_budget, gpu_budget,
                                                  max_active_scenes, min_free_gib, scratch_budget_gib,
                                                  partition_time_minutes, scene_attempts)
        else:
            call = supervise_house_tour_partitions.spawn(list(partitions), {
                **batch_args, "partition_time_minutes": partition_time_minutes, "scene_attempts": scene_attempts,
            })
        print(
            json.dumps(
                {
                    "batch": True,
                    "batch_key": batch_key(batch),
                    "batch_count": batch_count,
                    "total_partitions": partition_count(batch),
                    "submitted_partitions": list(partitions),
                    "item_ranges": [[span.start, span.stop] for span in bounds],
                    "supervisor_call_id": call.object_id,
                    **({"cpu_budget": cpu_budget, "gpu_budget": gpu_budget, "render_shards": shards} if cpu_budget
                       else {"max_a10_per_partition": shards}),
                },
                indent=2,
            ),
            flush=True,
        )
        return
    seed_list = [int(x.strip()) for x in seeds.split(",") if x.strip().lstrip("-").isdigit()]
    call = run_house_tour_pilot.spawn(
        seeds=seed_list or [0, 1, 2, 3, 5, 7, 11],
        room_count=room_count,
        frames=frames,
        samples=samples,
        resolution=(res_x, res_y),
        max_build_attempts=max_build_attempts,
        shards=shards,
        fps=fps,
        with_mixamos=with_mixamos,
        max_actors=max_actors,
        max_per_room=max_per_room,
        min_cam_dist=min_cam_dist,
        max_cam_dist=max_cam_dist,
        reuse_existing_blend=reuse_existing_blend,
        cam_speed_lo=cam_speed_lo,
        cam_speed_hi=cam_speed_hi,
        inject_only=inject_only,
        reuse_existing_mixamo=reuse_existing_mixamo,
        require_walker=require_walker,
        run_id=run_id,
        asset_catalog=asset_catalog,
        mixamo_pool=mixamo_pool,
        require_transitions=require_transitions,
        camera_speed_scale=camera_speed_scale or None,
        keep_intermediates=keep_intermediates,
    )
    print(
        json.dumps(
            {
                "pilot": "official_infinigen_house_tour",
                "with_mixamos": with_mixamos,
                "spawned": True,
                "call_id": getattr(call, "object_id", None) or str(call),
                "seeds": seed_list,
                "room_count": room_count,
                "frames": frames,
                "samples": samples,
                "resolution": [res_x, res_y],
                "shards": shards,
                "gpu": RENDER_GPU,
                "min_cam_dist": min_cam_dist,
                "max_actors": max_actors,
                "cam_speed_mps": [cam_speed_lo, cam_speed_hi],
                "inject_only": inject_only,
                "reuse_existing_mixamo": reuse_existing_mixamo,
                "run_id": run_id or None,
                "expect": f"{OUT_ROOT}/runs/{run_id or '<derived-run-id>'}/s{{seed}}_r{room_count}_f{frames}/dataset/",
            },
            indent=2,
        ),
        flush=True,
    )
