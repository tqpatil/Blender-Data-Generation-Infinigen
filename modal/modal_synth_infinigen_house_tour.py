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
import random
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


def _run(cmd: list[str], log_path: Path, *, env: dict | None = None) -> tuple[int, str]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w") as lf:
        lf.write("CMD " + " ".join(cmd) + "\n\n")
        lf.flush()
        proc = subprocess.run(
            cmd,
            stdout=lf,
            stderr=subprocess.STDOUT,
            text=True,
            env=env,
            check=False,
        )
    tail = log_path.read_text(errors="ignore")[-12000:]
    return int(proc.returncode), tail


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


def _scene_mixamo_selection(out: Path, run_id: str, seed: int, actor_seed: int, n_actors: int,
                            asset_catalog: str, mixamo_pool: str) -> tuple[Path, Path]:
    from lbmca.synth.house_tour_package import atomic_json
    from lbmca.synth.mixamo_assets import load_catalog, read_resolved, resolve_selection, select_scene

    if not (asset_catalog and mixamo_pool):
        raise ValueError("Provide both a pinned asset catalog and its prepared cache")
    catalog = load_catalog(asset_catalog)
    cache = Path(mixamo_pool)
    plan = select_scene(catalog, f"{run_id}/{seed}", actor_seed, max(n_actors, 1))
    path = out / "asset_selection.json"
    if path.exists():
        pinned = json.loads(path.read_text())
        if pinned["selection"] != plan:
            raise ValueError(f"Recorded Mixamo selection does not match this run: {path}")
        read_resolved(cache, pinned)
    else:
        # All misses are resolved by the prep process. Render workers never
        # upload a local roster or authenticate against Mixamo.
        pinned = resolve_selection(catalog, plan, cache)
        atomic_json(path, pinned)
    return path, cache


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
) -> dict:
    """CPU-only: plan calm one-orbit-per-room tour + save .blend (no Cycles).

    Infinigen assigns the entire fixed-goal RRT path to the specified frame
    range. Change ``frames`` to change the travel speed; the legacy speed
    inputs are recorded but do not retime a fixed-goal tour.
    """
    import os

    _use_checkout()
    from lbmca.synth.house_tour_camera_phases import SEGMENTS_NAME

    os.environ.setdefault("OMP_NUM_THREADS", str(GEN_CPU))
    os.environ.setdefault("OPENBLAS_NUM_THREADS", str(GEN_CPU))

    traj = int(trajectory_seed if trajectory_seed is not None else seed)
    volume.reload()
    out = _scene_dir(int(seed), int(room_count), int(frames), run_id)
    out.mkdir(parents=True, exist_ok=True)
    blend = out / "scene.blend"
    raw_blend = out / "_scene_rrt.blend"
    tmp_blend = out / "_scene_reorient.blend"
    segments_path = out / SEGMENTS_NAME
    segments_stage = out / f"_{SEGMENTS_NAME}"
    reorient_meta_path = out / "reorient_meta.json"
    doorways_json = out / "doorways.json"
    for stale in (raw_blend, tmp_blend, segments_path, segments_stage, reorient_meta_path, doorways_json):
        stale.unlink(missing_ok=True)
    script = Path(REMOTE_EXAMPLES) / "house_tour" / "render.py"
    if not script.is_file():
        raise RuntimeError(f"missing official example script: {script}")

    speed_lo = float(cam_speed_lo)
    speed_hi = float(cam_speed_hi)
    if int(frames) < 2:
        raise ValueError("A house tour needs at least two rendered frames")

    # Wrapper: official connected tour + exact accepted path anchors.
    wrap = out / "_build_wrap.py"
    wrap.write_text(
        "\n".join(
            [
                "import importlib.util, json, sys, random as _py_random",
                "from pathlib import Path",
                "from functools import partial as _partial",
                "import numpy as _np",
                f"path = Path({str(script)!r})",
                f"doorways_path = Path({str(doorways_json)!r})",
                "spec = importlib.util.spec_from_file_location('official_house_tour', path)",
                "mod = importlib.util.module_from_spec(spec)",
                "spec.loader.exec_module(mod)",
                "def _rooms_all_connected(rng, rooms, count_range=(4, 6)):",
                "    from infinigen2.util.errors import RejectedScene",
                "    room_count = len(rooms)",
                "    if room_count < 2:",
                "        raise RejectedScene('House does not contain the requested number of rooms')",
                "    by_idx = {int(room.room_index): room for room in rooms}",
                "    adjacency = {int(room.room_index): set(int(n) for n in room.neighbors.values()) for room in rooms}",
                "    # Cover the largest connected component (usually the whole house).",
                "    best = []",
                "    remaining = set(adjacency)",
                "    while remaining:",
                "        start = remaining.pop()",
                "        stack = [start]",
                "        comp = []",
                "        seen = {start}",
                "        while stack:",
                "            rid = stack.pop()",
                "            comp.append(rid)",
                "            for nxt in adjacency.get(rid, ()):",
                "                if nxt in seen or nxt not in adjacency:",
                "                    continue",
                "                seen.add(nxt)",
                "                remaining.discard(nxt)",
                "                stack.append(nxt)",
                "        if len(comp) > len(best):",
                "            best = comp",
                "    if len(best) < 2:",
                "        raise RejectedScene('Could not select a connected room covering')",
                "    # Randomize start by rotating order from a random seed room in the component.",
                "    start_i = int(rng.integers(0, len(best)))",
                "    start_id = best[start_i]",
                "    # BFS order from random start for Inf2 room tuple stability.",
                "    ordered = []",
                "    q = [start_id]",
                "    seen = {start_id}",
                "    while q:",
                "        rid = q.pop(0)",
                "        ordered.append(rid)",
                "        nbrs = sorted(adjacency.get(rid, ()))",
                "        if nbrs and hasattr(rng, 'permutation'):",
                "            nbrs = [int(x) for x in rng.permutation(nbrs)]",
                "        for nxt in nbrs:",
                "            if nxt in seen or nxt not in by_idx:",
                "                continue",
                "            seen.add(nxt)",
                "            q.append(nxt)",
                "    chosen = tuple(by_idx[i] for i in ordered if i in by_idx)",
                "    print(f'[build-wrap] touring {len(chosen)}/{room_count} rooms (full-house one-orbit)', flush=True)",
                "    try:",
                "        import sys as _sys",
                f"        _sys.path.insert(0, {REMOTE_LBMCA!r})",
                "        from lbmca.synth.house_tour_doorways import portals_from_rooms, room_records_from_rooms, write_doorways_json",
                "        portals = portals_from_rooms(chosen)",
                "        room_records = room_records_from_rooms(chosen)",
                "        write_doorways_json(",
                "            doorways_path,",
                "            portals,",
                "            allowed_rooms=[int(r.room_index) for r in chosen],",
                "            rooms=room_records,",
                "        )",
                "        print(f'[build-wrap] wrote {len(portals)} doorways + {len(room_records)} rooms → {doorways_path}', flush=True)",
                "    except Exception as e:",
                "        print(f'[build-wrap] doorway dump failed: {e}', flush=True)",
                "    return chosen",
                "mod._connected_rooms_rand = _rooms_all_connected",
                "import sys as _sys",
                f"_sys.path.insert(0, {REMOTE_LBMCA!r})",
                "import infinigen2.cameras.rrt as _rrt",
                "from lbmca.synth.house_tour_camera_phases import RRT_REVISION, build_camera_phases, capture_fixed_goal_path, timed_trace",
                "from lbmca.synth.house_tour_doorways import room_records_from_rooms",
                "from lbmca.synth.house_tour_layout import (",
                "    ordered_orbit_room_ids,",
                "    path_length_xyz,",
                "    select_clearance_orbit_ring,",
                "    tree_path,",
                ")",
                f"assert RRT_REVISION == {INFINIGEN_REV!r}, 'Review the RRT trace hook on pin changes'",
                "_GOAL_STATE = {}",
                "def _single_pass_goals(rng, colliders, rooms, height_range, camera_clearance, distance):",
                "    room_point = _partial(",
                "        mod._random_point_in_room,",
                "        rng,",
                "        colliders=colliders,",
                "        height_range=height_range,",
                "        camera_clearance=camera_clearance,",
                "    )",
                "    by_id = {int(room.room_index): room for room in rooms}",
                "    selected_ids = set(by_id)",
                "    adjacency = {rid: sorted(set(by_id[rid].neighbors.values()) & selected_ids) for rid in selected_ids}",
                "    start = int(rooms[0].room_index)",
                "    # numpy Generator -> stdlib Random for shuffle helpers",
                "    seed_i = int(rng.integers(0, 2**31 - 1)) if hasattr(rng, 'integers') else 0",
                "    py_rng = _py_random.Random(seed_i)",
                "    orbit_ids, parent = ordered_orbit_room_ids(adjacency, start, rng=py_rng)",
                "    room_meta = {int(r['id']): r for r in room_records_from_rooms([by_id[i] for i in orbit_ids])}",
                "    goals = []",
                "    goal_records = []",
                "    orbit_meta = []",
                "    def _append_goal(pt, *, kind, room_id=None, visit_id=None, look_at=None, **extra):",
                "        xyz = [float(pt[0]), float(pt[1]), float(pt[2])]",
                "        goals.append(_np.asarray(xyz, dtype=float))",
                "        goal_records.append({",
                "            'kind': kind,",
                "            'room_id': room_id,",
                "            'visit_id': visit_id,",
                "            'end_xyz': xyz,",
                "            'look_at': look_at,",
                "            **extra,",
                "        })",
                "    for visit_i, rid in enumerate(orbit_ids):",
                "        visit_id = f'visit-{visit_i:03d}'",
                "        room = by_id[rid]",
                "        rec = room_meta.get(rid) or {}",
                "        cx, cy = float(rec.get('center', [0.0, 0.0, 0.0])[0]), float(rec.get('center', [0.0, 0.0, 0.0])[1])",
                "        bounds = rec.get('bounds_xy') or [[cx - 1.0, cy - 1.0], [cx + 1.0, cy + 1.0]]",
                "        entry_xy = None",
                "        if visit_i > 0 and goals:",
                "            entry_xy = goals[-1][:2]",
                "        orbit = select_clearance_orbit_ring(",
                "            room_point,",
                "            room,",
                "            center_xy=(cx, cy),",
                "            bounds_xy=bounds,",
                "            entry_xy=entry_xy,",
                "            n=10,",
                "            n_samples=96,",
                "            min_waypoints=5,",
                "        )",
                "        wps = orbit.get('waypoints') or []",
                "        if len(wps) < 2:",
                "            wps = wps or [room_point(room)]",
                "            orbit = dict(orbit)",
                "            orbit['fallback'] = 'room_point_fallback'",
                "            orbit['waypoints'] = [[float(p[0]), float(p[1]), float(p[2])] for p in wps]",
                "            orbit['coverage_deg'] = 0.0",
                "            orbit['full_orbit'] = False",
                "            orbit['center_xy'] = [cx, cy]",
                "        if orbit.get('full_orbit'):",
                "            wps = [*wps, wps[0]]",
                "        status = 'point_fallback' if len(wps) == 1 else 'full' if orbit.get('full_orbit') else 'partial'",
                "        look = [cx, cy, 1.35]",
                "        goal_start = len(goals)",
                "        for wp in wps:",
                "            _append_goal(wp, kind='orbit', room_id=rid, visit_id=visit_id, look_at=look)",
                "        orbit_meta.append(",
                "            {",
                "                'room_id': rid,",
                "                'visit_index': visit_i,",
                "                'visit_id': visit_id,",
                "                'status': status,",
                "                'coverage_deg': orbit.get('coverage_deg'),",
                "                'full_orbit': orbit.get('full_orbit'),",
                "                'fallback': orbit.get('fallback'),",
                "                'n_waypoints': len(wps),",
                "                'n_samples': orbit.get('n_samples'),",
                "                'center_xy': orbit.get('center_xy') or [cx, cy],",
                "                'radius': orbit.get('radius'),",
                "                'goal_start': goal_start,",
                "                'goal_end': len(goals) - 1,",
                "            }",
                "        )",
                "        print(",
                "            f'[build-wrap] orbit room {rid} coverage={orbit.get(\"coverage_deg\")}deg '",
                "            f'waypoints={len(wps)} fallback={orbit.get(\"fallback\")}',",
                "            flush=True,",
                "        )",
                "        if visit_i + 1 >= len(orbit_ids):",
                "            continue",
                "        nxt = int(orbit_ids[visit_i + 1])",
                "        hop = tree_path(parent, rid, nxt)",
                "        # Transit-only doorway hops; never re-orbit connectors.",
                "        for a, b in zip(hop, hop[1:]):",
                "            door = mod._doorway_point(by_id[a], by_id[b], height_range)",
                "            _append_goal(",
                "                door,",
                "                kind='doorway',",
                "                look_at=[float(door[0]), float(door[1]), float(door[2])],",
                "                from_room=int(a), to_room=int(b), doorway_id=f'{min(a, b)}-{max(a, b)}',",
                "            )",
                "    _GOAL_STATE.update(camera_goals=goal_records, orbits=orbit_meta, orbit_room_order=orbit_ids)",
                "    return goals",
                "mod._tour_goals = _single_pass_goals",
                "_cam_attempt = mod._house_tour_camera_attempt",
                "def _calm_cam_attempt(rng, colliders, rooms, frame_start, frame_end, height_range, camera_clearance, speed_mps_range=(0.67, 1.0)):",
                "    _GOAL_STATE.clear()",
                "    with capture_fixed_goal_path(_rrt) as captured:",
                "        camera = _cam_attempt(",
                "            rng, colliders, rooms, frame_start, frame_end, height_range, camera_clearance, speed_mps_range",
                "        )",
                "    if camera is None:",
                "        return None",
                "    render = mod.bpy.context.scene.render",
                "    fps = render.fps / render.fps_base",
                "    try:",
                "        trace = timed_trace(camera.item(), captured, frame_end)",
                "        build_camera_phases(trace, _GOAL_STATE['camera_goals'], _GOAL_STATE['orbits'], frame_count=frame_end, fps=fps)",
                "    except ValueError as error:",
                "        print(f'[build-wrap] RRT phase timing rejected: {error}', flush=True)",
                "        mod.delete_object(camera.item())",
                "        return None",
                "    payload = json.loads(doorways_path.read_text())",
                "    portal_ids = {d['id'] for d in payload['doorways']}",
                "    if any(g['doorway_id'] not in portal_ids for g in _GOAL_STATE['camera_goals'] if g['kind'] == 'doorway'):",
                "        raise ValueError('Accepted RRT doorway goals disagree with the doorway layout')",
                "    length = path_length_xyz(trace['path_xyz'])",
                "    payload.update(_GOAL_STATE, accepted_camera_rrt=trace, path_length_m=length,",
                "        matched_speed_mps=length * fps / (frame_end - frame_start), duration_sec=frame_end / fps)",
                "    doorways_path.write_text(json.dumps(payload, indent=2))",
                "    return camera",
                "mod._house_tour_camera_attempt = _calm_cam_attempt",
                "sys.argv = [str(path), *sys.argv[1:]]",
                "mod.main()",
            ]
        )
    )

    cmd = [
        "python",
        str(wrap),
        "--seed",
        str(int(seed)),
        "--trajectory_seed",
        str(traj),
        "--frames",
        "1",
        str(int(frames)),
        "--room_count",
        str(int(room_count)),
        "--resolution",
        str(int(resolution[0])),
        str(int(resolution[1])),
        "--output",
        str(out / "build"),
        "--save_blend",
        str(raw_blend),
    ]
    t0 = time.time()
    print("[house-tour-build] " + " ".join(cmd), flush=True)
    rc, tail = _run(cmd, out / "build.log")
    elapsed = time.time() - t0
    # bpy/infinigen often SIGSEGV (-11) on teardown *after* a successful save.
    saved = raw_blend.is_file() and raw_blend.stat().st_size > 1_000_000
    ok = saved and (rc == 0 or rc == -11 or "Saved" in tail)
    rejected = ("RejectedScene" in tail or "rejected" in tail.lower()) and not saved

    reorient_meta = None
    if ok:
        reorient_script = Path(REMOTE_LBMCA) / "lbmca/synth/blender_reorient_house_tour_camera.py"
        re_cmd = [
            "python",
            str(reorient_script),
            "--blend",
            str(raw_blend),
            "--out-blend",
            str(tmp_blend),
            "--layout-json",
            str(doorways_json),
            "--frames",
            "1",
            str(int(frames)),
            "--segments-out",
            str(segments_stage),
            "--meta-out",
            str(reorient_meta_path),
        ]
        print("[house-tour-reorient] " + " ".join(re_cmd), flush=True)
        re_rc, re_tail = _run(re_cmd, out / "reorient.log")
        re_ok = (
            re_rc in (0, -11) and tmp_blend.is_file() and tmp_blend.stat().st_size > 1_000_000
            and segments_stage.is_file() and reorient_meta_path.is_file()
        )
        if re_ok:
            reorient_meta = json.loads(reorient_meta_path.read_text())
            tmp_blend.replace(blend)
            segments_stage.replace(segments_path)
            raw_blend.unlink()
            print("[house-tour-reorient] inward look-at and exact phases exported", flush=True)
        else:
            reorient_meta = {"ok": False, "rc": re_rc, "log_tail": re_tail[-2000:]}
            print(f"[house-tour-reorient] failed rc={re_rc}; no authoritative camera export", flush=True)
        ok = re_ok

    orbit_summary = None
    if doorways_json.is_file():
        try:
            layout = json.loads(doorways_json.read_text())
            orbit_summary = {
                "orbit_room_order": layout.get("orbit_room_order"),
                "path_length_m": layout.get("path_length_m"),
                "matched_speed_mps": layout.get("matched_speed_mps"),
                "n_visits": len(layout.get("orbits") or []),
                "n_orbits": sum(v["status"] != "point_fallback" for v in layout.get("orbits", [])),
                "n_segments": reorient_meta.get("n_segments") if reorient_meta else None,
            }
        except Exception:
            orbit_summary = None

    meta = {
        "ok": ok,
        "rejected": rejected and not ok,
        "seed": int(seed),
        "trajectory_seed": traj,
        "room_count": int(room_count),
        "frames": int(frames),
        "resolution": list(resolution),
        "blend": str(blend) if ok else None,
        "bytes": blend.stat().st_size if ok else 0,
        "camera_segments": str(segments_path) if ok else None,
        "elapsed_sec": round(elapsed, 2),
        "rc": rc,
        "segfault_after_save": bool(saved and rc == -11),
        "pipeline_version": PIPELINE_VERSION,
        "requested_cam_speed_range": [speed_lo, speed_hi],
        "orbit": orbit_summary,
        "reorient": reorient_meta,
        "log_tail": tail[-4000:],
    }
    (out / "build_meta.json").write_text(json.dumps(meta, indent=2))
    volume.commit()
    print(json.dumps({k: v for k, v in meta.items() if k != "log_tail"}, indent=2), flush=True)
    if not ok:
        print(tail[-2000:], flush=True)
    return meta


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
    """Place Mixamos with per-room quotas and camera-frustum visibility ranking.

    When ``actor_seed`` is None, a fresh random action seed is chosen so each
    pipeline run gets new loco/emote picks (still validated against constraints).
    """
    import os
    import secrets
    import sys

    os.environ.setdefault("OMP_NUM_THREADS", str(GEN_CPU))
    if REMOTE_LBMCA not in sys.path:
        sys.path.insert(0, REMOTE_LBMCA)

    volume.reload()
    out = _scene_dir(int(seed), int(room_count), int(frames), run_id)
    src = out / "scene.blend"
    dst = out / "scene_mixamo.blend"
    if not src.is_file():
        raise RuntimeError(f"missing blend: {src}")
    action_seed = int(actor_seed) if actor_seed is not None else int(secrets.randbits(31))
    script = Path(REMOTE_LBMCA) / "lbmca/synth/blender_inject_mixamos_house_tour.py"
    meta_path = out / "inject_meta.json"
    candidate_blend = out / "_scene_mixamo_candidate.blend"
    candidate_meta = out / "_inject_candidate.json"
    for path in (candidate_blend, candidate_meta):
        path.unlink(missing_ok=True)
    selection_file, cache = _scene_mixamo_selection(out, run_id, seed, action_seed, max_actors, asset_catalog, mixamo_pool)
    volume.commit()
    cmd = [
        "python",
        str(script),
        "--blend",
        str(src),
        "--out-blend",
        str(candidate_blend),
        "--mixamo-dir",
        str(cache),
        "--seed",
        str(action_seed),
        "--frames",
        "1",
        str(int(frames)),
        "--max-actors",
        str(int(max_actors)),
        "--max-per-room",
        str(int(max_per_room)),
        "--min-cam-dist",
        str(float(min_cam_dist)),
        "--max-cam-dist",
        str(float(max_cam_dist)),
        "--resample-tries",
        "10",
        "--meta-out",
        str(candidate_meta),
    ]
    if enable_walks:
        cmd.append("--enable-walks")
    else:
        cmd.append("--no-enable-walks")
    cmd += ["--asset-selection", str(selection_file)]
    t0 = time.time()
    print(
        f"[house-tour-inject] action_seed={action_seed} enable_walks={enable_walks} "
        + " ".join(cmd),
        flush=True,
    )
    rc, tail = _run(cmd, out / "inject.log")
    saved = candidate_blend.is_file() and candidate_blend.stat().st_size > 1_000_000
    evaluated = {}
    if candidate_meta.is_file():
        try:
            evaluated = json.loads(candidate_meta.read_text())
        except ValueError:
            pass
    ok = saved and evaluated.get("ok") is True and rc in (0, -11)
    if ok:
        candidate_blend.replace(dst)
        evaluated["blend_out"] = str(dst)
        candidate_meta.write_text(json.dumps(evaluated, indent=2))
        candidate_meta.replace(meta_path)
    meta = {
        "ok": ok,
        "seed": int(seed),
        "actor_revision": _actor_revision(),
        "action_seed": int(action_seed),
        "enable_walks": bool(enable_walks),
        "blend": str(dst) if ok else None,
        "bytes": dst.stat().st_size if ok else 0,
        "elapsed_sec": round(time.time() - t0, 2),
        "rc": rc,
        "min_cam_dist": float(min_cam_dist),
        "segfault_after_save": bool(saved and rc == -11),
        "log_tail": tail[-4000:],
    }
    if evaluated:
        meta["inject"] = evaluated
    (out / "inject_run_meta.json").write_text(json.dumps(meta, indent=2))
    volume.commit()
    print(json.dumps({k: v for k, v in meta.items() if k != "log_tail"}, indent=2), flush=True)
    if not ok:
        print(tail[-2000:], flush=True)
    return meta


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
    """Render a contiguous slice of an already-built tour blend."""
    import os

    os.environ.setdefault("OMP_NUM_THREADS", "4")

    _use_checkout()
    from lbmca.synth.house_tour_package import atomic_json, validate_render_shard

    volume.reload()
    out = _scene_dir(int(seed), int(room_count), int(frames), run_id)
    blend = out / blend_name
    if not blend.is_file():
        raise RuntimeError(f"missing blend: {blend}")
    shard_out = out / shard_dirname / f"f{frame_start:04d}_{frame_end:04d}"
    identity = _identity({"pipeline": PIPELINE_VERSION, "run_id": run_id, "samples": samples,
                          "resolution": resolution, "blend": blend_name,
                          "blend_stat": [blend.stat().st_size, blend.stat().st_mtime_ns]})
    try:
        saved = json.loads((shard_out / "shard_meta.json").read_text())
        if saved.get("ok") and saved.get("identity") == identity:
            validate_render_shard(shard_out / "Camera", frame_start, frame_end, resolution)
            return {**saved, "reused": True}
    except (OSError, ValueError, KeyError):
        pass
    if shard_out.exists():
        shutil.rmtree(shard_out)
    shard_out.mkdir(parents=True)

    # Thin wrapper so we can force GPU Cycles + OIDN denoised RGB.
    wrapper = shard_out / "_render_wrap.py"
    wrapper.write_text(
        "\n".join(
            [
                "import importlib.util, os, sys",
                "from pathlib import Path",
                f"device = {device!r}",
                "from infinigen2.exporters.render_cycles import DenoiseMode",
                "from infinigen2.exporters.util.format import ExportType, RenderPass",
                f"path = Path({str(Path(REMOTE_EXAMPLES) / 'house_tour' / 'render.py')!r})",
                "spec = importlib.util.spec_from_file_location('official_house_tour', path)",
                "mod = importlib.util.module_from_spec(spec)",
                "spec.loader.exec_module(mod)",
                "orig = mod.render_cycles",
                "# Furnished + Mixamo scenes can exceed the example's 32M triangle budget.",
                "for _attr in ('RENDER_TRIS_LIMIT', 'MAX_RENDER_TRIS', 'TRIANGLE_LIMIT', 'render_tris_limit'):",
                "    if hasattr(mod, _attr):",
                "        try:",
                "            setattr(mod, _attr, 80_000_000)",
                "            print(f'[render-wrap] raised {_attr}=80M', flush=True)",
                "        except Exception:",
                "            pass",
                "# Infinigen's pre-render material lint rejects Mixamo FBX graphs;",
                "# skip it for this pilot (house materials remain untouched upstream).",
                "try:",
                "    def _noop(*a, **k):",
                "        return None",
                "    import infinigen2.exporters.render_cycles as rc",
                "    import infinigen2.exporters.render_error_check.pre_render_validity as prv",
                "    import infinigen2.exporters.render_error_check.material_nodes as mn",
                "    prv.render_validity_check = _noop",
                "    rc.render_validity_check = _noop",
                "    mn.assert_material_nodes_valid = _noop",
                "    print('[render-wrap] bypassed render_validity_check', flush=True)",
                "except Exception as e:",
                "    print(f'[render-wrap] could not bypass validity check: {e}', flush=True)",
                "def render(**kwargs):",
                "    import bpy",
                "    bpy.context.scene.render.threads_mode = 'FIXED'",
                "    bpy.context.scene.render.threads = 4",
                "    # Fireflies + shimmer: tight clamps, low adaptive noise, static seed, OIDN albedo+normal.",
                "    try:",
                "        cyc = bpy.context.scene.cycles",
                "        cyc.sample_clamp_indirect = 3.0",
                "        cyc.sample_clamp_direct = 10.0",
                "        cyc.use_adaptive_sampling = True",
                "        cyc.adaptive_threshold = 0.002",
                "        if hasattr(cyc, 'adaptive_min_samples'):",
                "            cyc.adaptive_min_samples = max(int(getattr(cyc, 'adaptive_min_samples', 0) or 0), 96)",
                "        if hasattr(cyc, 'use_animated_seed'):",
                "            cyc.use_animated_seed = False",
                "        if hasattr(cyc, 'denoising_input_passes'):",
                "            cyc.denoising_input_passes = 'RGB_ALBEDO_NORMAL'",
                "        print('[render-wrap] clamp d=10 i=3; adaptive_threshold=0.002 min=96 static_seed denoise=BEST', flush=True)",
                "    except Exception as e:",
                "        print(f'[render-wrap] clamp skipped: {e}', flush=True)",
                "    # Official example requests raw IMAGE; swap to IMAGE_DENOISED so OIDN runs.",
                "    rps = list(kwargs.get('render_passes') or [])",
                "    if rps:",
                "        fixed = []",
                "        for rp in rps:",
                "            if getattr(rp, 'type', None) == ExportType.IMAGE:",
                "                # Keep %c/%f.png so packer still finds Camera/*.png",
                "                fixed.append(RenderPass(ExportType.IMAGE_DENOISED, rp.path, rp.data_type))",
                "            else:",
                "                fixed.append(rp)",
                "        kwargs['render_passes'] = fixed",
                "    kwargs['sample_clamp_indirect'] = 3.0",
                "    kwargs['sample_clamp_direct'] = 10.0",
                "    try:",
                "        return orig(**kwargs, device_type=device, denoise_mode=DenoiseMode.BEST)",
                "    except TypeError:",
                "        try:",
                "            return orig(**kwargs, denoise_mode=DenoiseMode.BEST)",
                "        except TypeError:",
                "            return orig(**kwargs)",
                "mod.render_cycles = render",
                # Mixamo FBX can leave an extra Camera; keep the tour camera only.
                "def load_scene(blend):",
                "    import bpy, procfunc as pf",
                "    bpy.ops.wm.open_mainfile(filepath=str(blend))",
                "    scene_objects = list(bpy.context.scene.objects)",
                "    objects = [pf.Object(o) for o in scene_objects if o.type == 'MESH']",
                "    lights = [pf.LightObject(o) for o in scene_objects if o.type == 'LIGHT']",
                "    cams = [o for o in scene_objects if o.type == 'CAMERA']",
                "    keep = next((c for c in cams if c.name == 'Camera'), cams[0] if cams else None)",
                "    if keep is None:",
                "        raise ValueError(f'no camera in {blend}')",
                "    for c in list(cams):",
                "        if c != keep:",
                "            bpy.data.objects.remove(c, do_unlink=True)",
                "    keep.name = 'Camera'",
                "    bpy.context.scene.camera = keep",
                "    # Dense sofas/aliases can blow the official 32M triangle gate; clamp subdiv.",
                "    n_clamp = 0",
                "    for o in list(bpy.data.objects):",
                "        if o.type != 'MESH':",
                "            continue",
                "        for m in list(o.modifiers):",
                "            if m.type != 'SUBSURF':",
                "                continue",
                "            lvl = int(getattr(m, 'levels', 0) or 0)",
                "            rlvl = int(getattr(m, 'render_levels', 0) or 0)",
                "            if max(lvl, rlvl) > 1:",
                "                m.levels = min(lvl, 1)",
                "                m.render_levels = min(rlvl, 1)",
                "                n_clamp += 1",
                "    print(f'[render-wrap] cameras kept=1 removed={len(cams)-1} subdiv_clamped={n_clamp}', flush=True)",
                "    return objects, lights, pf.CameraObject(keep), {}",
                "mod.load_scene = load_scene",
                "from procfunc.util.teardown import skip_teardown_on_exit",
                "sys.argv = [str(path), *sys.argv[1:]]",
                "with skip_teardown_on_exit():",
                "    mod.main()",
            ]
        )
    )
    cmd = [
        "python",
        str(wrapper),
        "--seed",
        str(int(seed)),
        "--frames",
        "1",
        str(int(frames)),
        "--render_frames",
        str(int(frame_start)),
        str(int(frame_end)),
        "--resolution",
        str(int(resolution[0])),
        str(int(resolution[1])),
        "--samples",
        str(int(samples)),
        "--max_render_tris",
        "80000000",
        "--load_blend",
        str(blend),
        "--output",
        str(shard_out),
    ]
    t0 = time.time()
    print("[house-tour-render] " + " ".join(cmd), flush=True)
    rc, tail = _run(cmd, shard_out / "render.log")
    pngs = sorted(shard_out.glob("Camera/*.png"))
    expect = int(frame_end) - int(frame_start) + 1
    try:
        validate_render_shard(shard_out / "Camera", frame_start, frame_end, resolution)
        validation_error = None
    except (ValueError, KeyError, OSError) as exc:
        validation_error = str(exc)
    meta = {
        "ok": validation_error is None and rc in (0, -11),
        "validation_error": validation_error,
        "identity": identity,
        "pipeline_version": PIPELINE_VERSION,
        "seed": int(seed),
        "frame_start": int(frame_start),
        "frame_end": int(frame_end),
        "n_png": len(pngs),
        "expect_png": expect,
        "samples": samples,
        "elapsed_sec": round(time.time() - t0, 2),
        "rc": rc,
        "device": device,
        "blend": str(blend),
        "shard_out": str(shard_out),
        "log_tail": tail[-3000:],
    }
    atomic_json(shard_out / "shard_meta.json", meta)
    volume.commit()
    print(json.dumps({k: v for k, v in meta.items() if k != "log_tail"}, indent=2), flush=True)
    if not meta["ok"]:
        print(tail[-2000:], flush=True)
        if device.upper() == "CUDA":
            print("[house-tour-render] CUDA sparse/failed — retrying shard on CPU+OIDN", flush=True)
            return render_house_tour_shard.local(
                seed=seed,
                room_count=room_count,
                frames=frames,
                frame_start=frame_start,
                frame_end=frame_end,
                samples=samples,
                resolution=resolution,
                device="CPU",
                blend_name=blend_name,
                shard_dirname=shard_dirname,
                run_id=run_id,
            )
    return meta


@app.function(
    image=gen_image,
    volumes={VOLUME_MOUNT: volume},
    timeout=60 * 45,
    memory=8192,
    cpu=2,
    scaledown_window=IDLE,
)
def render_flush_mask_chunk(cmd: list[str], start: int, stop: int, log_dir: str) -> None:
    volume.reload()
    env = {**os.environ, "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"}
    rc, log = _run(cmd + ["--start", str(start), "--stop", str(stop)], Path(log_dir) / f"{start:05d}.log", env=env)
    if rc:
        raise RuntimeError(f"Doorway chunk {start}:{stop} failed ({rc}): {log[-1500:]}")
    volume.commit()
    print(log.rsplit("\nFACES ", 1)[-1].splitlines()[-1], flush=True)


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
) -> dict:
    """Publish a complete calibrated package; no RGB-only or legacy-door fallback."""
    import numpy as np

    _use_checkout()
    from lbmca.synth.house_tour_package import (
        PACKAGE_FILES, atomic_json, encode_rgb_sequence, package_inventory, render_shard_sequence, validate_video,
    )
    from lbmca.synth.house_tour_camera_data import write_camera_trajectory
    from lbmca.synth.house_tour_camera_phases import load_camera_segments

    volume.reload()
    started = time.monotonic()
    out = _scene_dir(int(seed), int(room_count), int(frames), run_id)
    dest = out / "dataset"
    if (dest / "scene_manifest.json").is_file():
        existing = json.loads((dest / "scene_manifest.json").read_text())
        if (existing.get("pipeline_version") != PIPELINE_VERSION or existing.get("run_id") != run_id
                or existing.get("fps") != fps or existing.get("size") != list(resolution)
                or not set(PACKAGE_FILES) <= existing.get("artifacts", {}).keys()
                or package_inventory(dest, existing["artifacts"]) != existing["artifacts"]):
            raise ValueError(f"Published package failed identity/integrity checks: {dest}")
        return {**existing, "reused": True}
    if dest.exists():
        raise ValueError(f"Refusing to overwrite an existing package without a manifest: {dest}")

    raw_rgb = out / shard_dirname
    blend = out / ("scene_mixamo.blend" if "mixamo" in shard_dirname else "scene.blend")
    layout = out / "doorways.json"
    phase_path = out / "camera_segments.json"
    if not all(p.is_file() for p in (blend, layout, phase_path)):
        raise FileNotFoundError(f"Expected render blend, layout, and authoritative camera phases in {out}")
    phases = load_camera_segments(phase_path, frame_count=frames)
    rgb, camera = render_shard_sequence(raw_rgb, frames, resolution)
    render_workers = sorted(
        (json.loads(path.read_text()) for path in raw_rgb.glob("f*/shard_meta.json")),
        key=lambda worker: worker["frame_start"],
    )
    stage = out / ".pack-flush"
    stage.mkdir(exist_ok=True)
    cmd = _doorway_python() + [
        "--blend", str(blend), "--layout", str(layout), "--rgb-shards", str(raw_rgb),
        "--out", str(stage), "--calibration-shards", str(raw_rgb),
        "--mode", "flush-opening", "--camera-profile", "infinigen-cycles", "--fps", str(fps),
        "--chunk-size", str(MASK_CHUNK_FRAMES),
    ]
    # Cap per-scene mask fan-out separately from GPU shards. Completed chunks
    # remain resumable and are keyed to the exact camera/RGB provenance.
    wave_size = MASK_CHUNK_FRAMES * MASK_WORKERS_PER_SCENE
    for wave in range(0, frames, wave_size):
        jobs = [render_flush_mask_chunk.spawn(cmd, start, min(start + MASK_CHUNK_FRAMES, frames), str(out / "mask_logs"))
                for start in range(wave, min(wave + wave_size, frames), MASK_CHUNK_FRAMES)]
        for job in jobs:
            job.get()
    volume.reload()
    env = {**os.environ, "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"}
    rc, log = _run(cmd + ["--action", "finalize"], out / "doorway_masks.log", env=env)
    if rc:
        raise RuntimeError(f"Doorway finalization failed ({rc}): {log[-2000:]}")
    annotate = json.loads((stage / "doorway_mask_meta.json").read_text())
    if (annotate["mode"] != "flush_opening" or not annotate["checked_exported_camera"]
            or annotate["tensor"]["shape"] != [frames, *resolution[::-1]]
            or annotate["tensor"]["backend"] != "torch"):
        raise ValueError("Invalid calibrated mask export")
    if any(segment.get("doorway_hops") for segment in phases["segments"]) and not annotate["n_nonempty_masks"]:
        raise ValueError("A doorway-crossing tour produced no visible doorway pixels")

    # Stage all final files in a sibling directory, then publish by rename.
    publish = out / ".publish"
    if publish.exists():
        shutil.rmtree(publish)
    publish.mkdir()
    encode_rgb_sequence(rgb, publish / "video.mp4", resolution, fps)
    write_camera_trajectory(publish / "camera_trajectory.npz", frame_id=np.arange(1, frames + 1), **camera)
    atomic_json(publish / "camera_segments.json", {**phases, "playback_fps": fps})
    shutil.copyfile(layout, publish / "doorways.json")
    for name in ("video_doors.mp4", "doorway_masks.pt", "doorway_mask_runtime.json"):
        (stage / name).replace(publish / name)
    annotate["tensor"]["path"] = "doorway_masks.pt"
    atomic_json(publish / "doorway_mask_meta.json", annotate)
    for path in (publish / "video.mp4", publish / "video_doors.mp4"):
        validate_video(path, frames, resolution, fps)
    optional = []
    for name in ("build_meta.json", "inject_meta.json", "asset_selection.json"):
        if (out / name).is_file():
            shutil.copyfile(out / name, publish / name)
            optional.append(name)
    artifacts = package_inventory(publish, (*PACKAGE_FILES, *optional))
    meta = {"ok": True, "overlay_ok": True, "pipeline_version": PIPELINE_VERSION, "run_id": run_id,
            "schema_version": 1, "seed": seed, "n_frames": frames, "size": list(resolution), "fps": fps,
            "mp4": str(dest / "video.mp4"), "overlay_mp4": str(dest / "video_doors.mp4"),
            "doorway_masks_pt": str(dest / "doorway_masks.pt"), "package": str(dest),
            "bytes": sum(x["bytes"] for x in artifacts.values()), "artifacts": artifacts,
            "render_workers": [
                {key: worker[key] for key in ("frame_start", "frame_end", "elapsed_sec", "samples", "device")
                 if key in worker}
                for worker in render_workers
            ],
            "pack_elapsed_sec": time.monotonic() - started}
    atomic_json(publish / "scene_manifest.json", meta)
    publish.rename(dest)
    volume.commit()
    if run_id and not keep_intermediates:
        for directory in (raw_rgb, stage, out / "mask_logs", out / "build"):
            shutil.rmtree(directory, ignore_errors=True)
        for name in ("scene.blend", "scene_mixamo.blend", "scene.blend1", "scene_reorient.blend"):
            (out / name).unlink(missing_ok=True)
        volume.commit()
    print(json.dumps(meta, indent=2), flush=True)
    return meta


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
) -> dict:
    """Try seeds until one completes build (+ Mixamo) + shard-render + pack."""
    if with_mixamos and not (asset_catalog and mixamo_pool):
        raise ValueError("Actor tours need --asset-catalog and --mixamo-pool; see docs/house_tour_dataset.md")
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
                seed, room_count, frames, fps, shard_dirname, resolution, run_id, keep_intermediates,
            )
            return {"ok": True, "pack": saved, "build": {"seed": seed, "reused": True},
                    "volume_path": str(scene_dir), "pipeline_version": PIPELINE_VERSION, "attempts": attempts}
        existing = scene_dir / "scene.blend"
        if (reuse_existing_blend and existing.is_file() and (scene_dir / "camera_segments.json").is_file()
                and (scene_dir / "build_meta.json").is_file()
                and json.loads((scene_dir / "build_meta.json").read_text()).get("ok")):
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
                intents = set()
                for actor in inj.get("actors") or []:
                    if actor.get("role") != "translating_emoter" or not actor.get("validation", {}).get("ok"):
                        continue
                    visible = actor.get("visible_motion_frames_estimate", {})
                    join = sum(visible.get(phase, 0) for phase in ("step_turn", "walk", "curve", "accelerate", "brake"))
                    if visible.get("translating_emote", 0) >= 8 and join >= 8:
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
) -> dict:
    """Run one bounded partition; publish success only from a validated package."""
    _use_checkout()
    from lbmca.synth.house_tour_batch import (
        atomic_json, batch_key, file_sha256, item_identity, make_batch, partition_bounds, partition_report,
        partition_report_path, read_partition_report, scene_expectation, validate_scene_package,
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
    )
    if batch["pipeline_version"] != PIPELINE_VERSION:
        raise RuntimeError("batch fingerprint pipeline version must match the renderer")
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
        except modal.exception.TimeoutError as exc:
            if type(exc) is modal.exception.TimeoutError:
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
        pilot_call_id = prior.get("pilot_call_id") if prior.get("status") == "running" else None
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
                        room_count=room_count, frames=frames, samples=samples, resolution=resolution,
                        max_build_attempts=len(identity["seed_candidates"]), shards=shards, fps=fps,
                        with_mixamos=with_mixamos, require_walker=require_walker,
                        max_actors=max_actors, max_per_room=max_per_room,
                        min_cam_dist=min_cam_dist, max_cam_dist=max_cam_dist,
                        cam_speed_lo=cam_speed_lo, cam_speed_hi=cam_speed_hi,
                        reuse_existing_blend=True, reuse_existing_mixamo=True,
                        require_transitions=require_transitions, asset_catalog=asset_catalog,
                        mixamo_pool=mixamo_pool,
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
                except TimeoutError:
                    # The client transport can also expire its local wait
                    # with the built-in exception. Do not lose a live call ID.
                    return finished("time_budget")
                except modal.exception.TimeoutError as exc:
                    if type(exc) is modal.exception.TimeoutError:
                        # The pilot has its own hard timeout; retaining its ID
                        # lets a follow-up controller reattach immediately.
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
        if not 1 <= submit_partitions <= MAX_PARTITIONS_PER_SUBMISSION:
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
        )
        batch = make_batch(name=batch_args["batch_name"], **{
            k: v for k, v in batch_args.items() if k != "batch_name"
        })
        partitions = range(partition_index, partition_index + submit_partitions)
        # Validate all requested partitions before spawning any work.
        bounds = [partition_bounds(batch, i) for i in partitions]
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
                    "max_a10_per_partition": shards,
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
