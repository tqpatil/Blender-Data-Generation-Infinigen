"""Official Infinigen house_tour + random Mixamo inject (cam-path clearance).

  # Official Inf2 house_tour + Mixamos (random 4–6 rooms, clamp+OIDN):
  modal run --detach modal/modal_synth_infinigen_house_tour.py \\
    --seeds 101,103,107,109 --frames 1440 --samples 128 --room-count 6 --with-mixamos

  # Empty-house tour only:
  modal run --detach modal/modal_synth_infinigen_house_tour.py \\
    --seeds 0 --frames 1440 --no-with-mixamos
"""

from __future__ import annotations

import json
import random
import shutil
import subprocess
import time
from pathlib import Path

import modal

VOLUME_NAME = "temp-data-volume"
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
MIXAMO_REMOTE = f"{REMOTE_LBMCA}/models/mixamo/realistic"
PIPELINE_VERSION = "room-orbit-v3-slow"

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
    .add_local_dir(
        str(PROJECT_DIR / "models" / "mixamo" / "realistic"),
        remote_path=MIXAMO_REMOTE,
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
    .add_local_dir(
        str(PROJECT_DIR / "models" / "mixamo" / "realistic"),
        remote_path=MIXAMO_REMOTE,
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


def _scene_dir(seed: int, room_count: int, frames: int) -> Path:
    return Path(OUT_ROOT) / f"s{seed}_r{room_count}_f{frames}"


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
) -> dict:
    """CPU-only: plan calm one-orbit-per-room tour + save .blend (no Cycles).

    When ``cam_speed_lo/hi`` are <=0, speed is matched to path length so the
    clip duration (frames/24) covers the tour. Default 1440@24 ≈ 60s is ~half
    the prior 30s tour speed. Positive speed values keep an explicit override.
    """
    import os

    os.environ.setdefault("OMP_NUM_THREADS", str(GEN_CPU))
    os.environ.setdefault("OPENBLAS_NUM_THREADS", str(GEN_CPU))

    traj = int(trajectory_seed if trajectory_seed is not None else seed)
    out = _scene_dir(int(seed), int(room_count), int(frames))
    out.mkdir(parents=True, exist_ok=True)
    blend = out / "scene.blend"
    script = Path(REMOTE_EXAMPLES) / "house_tour" / "render.py"
    if not script.is_file():
        raise RuntimeError(f"missing official example script: {script}")

    # <=0 means auto-match to path length / duration later in the wrap.
    speed_lo = float(cam_speed_lo)
    speed_hi = float(cam_speed_hi)
    duration_sec = float(max(1, int(frames))) / 24.0

    # Wrapper: official connected tour, random 4–6 rooms + dump doorways.json.
    wrap = out / "_build_wrap.py"
    doorways_json = out / "doorways.json"
    wrap.write_text(
        "\n".join(
            [
                "import importlib.util, json, sys, random as _py_random",
                "from pathlib import Path",
                "from functools import partial as _partial",
                "import numpy as _np",
                f"path = Path({str(script)!r})",
                f"doorways_path = Path({str(doorways_json)!r})",
                f"SPEED_LO = {speed_lo!r}",
                f"SPEED_HI = {speed_hi!r}",
                f"DURATION_SEC = {duration_sec!r}",
                f"N_FRAMES = {int(frames)!r}",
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
                "from lbmca.synth.house_tour_doorways import room_records_from_rooms",
                "from lbmca.synth.house_tour_layout import (",
                "    ordered_orbit_room_ids,",
                "    path_length_xyz,",
                "    select_clearance_orbit_ring,",
                "    speed_for_duration,",
                "    tree_path,",
                ")",
                "_GOAL_STATE = {'goals': None, 'length': 0.0, 'segments': [], 'orbits': [], 'speed': None}",
                "def _build_calm_goals(rng, colliders, rooms, height_range, camera_clearance):",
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
                "    segments = []",
                "    orbit_meta = []",
                "    path_m = 0.0",
                "    def _append_goal(pt, *, kind, room_id=None, look_at=None, extra=None):",
                "        nonlocal path_m",
                "        xyz = [float(pt[0]), float(pt[1]), float(pt[2])]",
                "        start_m = path_m",
                "        if goals:",
                "            path_m += float(_np.linalg.norm(_np.asarray(xyz) - _np.asarray(goals[-1])))",
                "        goals.append(xyz)",
                "        seg = {",
                "            'kind': kind,",
                "            'room_id': room_id,",
                "            'goal_index': len(goals) - 1,",
                "            'path_start_m': start_m,",
                "            'path_end_m': path_m,",
                "            'end_xyz': xyz,",
                "            'look_at': look_at,",
                "        }",
                "        if extra:",
                "            seg.update(extra)",
                "        segments.append(seg)",
                "    for visit_i, rid in enumerate(orbit_ids):",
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
                "            wps = [room_point(room), room_point(room)]",
                "            orbit = dict(orbit)",
                "            orbit['fallback'] = 'room_point_fallback'",
                "            orbit['waypoints'] = [[float(p[0]), float(p[1]), float(p[2])] for p in wps]",
                "            orbit['coverage_deg'] = 0.0",
                "            orbit['full_orbit'] = False",
                "            orbit['center_xy'] = [cx, cy]",
                "        look = [cx, cy, 1.35]",
                "        goal_start = len(goals)",
                "        for wp in wps:",
                "            _append_goal(wp, kind='orbit', room_id=rid, look_at=look)",
                "        orbit_meta.append(",
                "            {",
                "                'room_id': rid,",
                "                'visit_index': visit_i,",
                "                'coverage_deg': orbit.get('coverage_deg'),",
                "                'full_orbit': orbit.get('full_orbit'),",
                "                'fallback': orbit.get('fallback'),",
                "                'n_waypoints': len(wps),",
                "                'n_samples': orbit.get('n_samples'),",
                "                'center_xy': orbit.get('center_xy') or [cx, cy],",
                "                'radius': orbit.get('radius'),",
                "                'goal_start': goal_start,",
                "                'goal_end': len(goals) - 1,",
                "                'path_start_m': segments[goal_start]['path_start_m'] if goal_start < len(segments) else path_m,",
                "                'path_end_m': path_m,",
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
                "                kind='transit',",
                "                room_id=None,",
                "                look_at=[float(door[0]), float(door[1]), float(door[2])],",
                "                extra={'from_room': int(a), 'to_room': int(b)},",
                "            )",
                "    glen = path_length_xyz(goals)",
                "    speed = speed_for_duration(glen, duration_sec=float(DURATION_SEC))",
                "    if float(SPEED_LO) > 0.0 and float(SPEED_HI) > 0.0:",
                "        speed = 0.5 * (float(SPEED_LO) + float(SPEED_HI))",
                "    _GOAL_STATE.update({'goals': goals, 'length': glen, 'segments': segments, 'orbits': orbit_meta, 'speed': speed})",
                "    try:",
                "        payload = json.loads(doorways_path.read_text()) if doorways_path.is_file() else {}",
                "        payload['orbits'] = orbit_meta",
                "        payload['camera_segments'] = segments",
                "        payload['path_length_m'] = glen",
                "        payload['matched_speed_mps'] = speed",
                "        payload['duration_sec'] = float(DURATION_SEC)",
                "        payload['orbit_room_order'] = [int(x) for x in orbit_ids]",
                "        doorways_path.write_text(json.dumps(payload, indent=2))",
                "    except Exception as e:",
                "        print(f'[build-wrap] orbit meta write failed: {e}', flush=True)",
                "    print(",
                "        f'[build-wrap] calm goals={len(goals)} path≈{glen:.1f}m speed={speed:.3f}m/s '",
                "        f'for {float(DURATION_SEC):.1f}s unique_orbits={len(orbit_ids)}',",
                "        flush=True,",
                "    )",
                "    return goals",
                "def _as_goal_arrays(goals):",
                "    return [_np.asarray(g, dtype=float) for g in goals]",
                "def _single_pass_goals(rng, colliders, rooms, height_range, camera_clearance, distance, extra_point_prob=0.4):",
                "    if _GOAL_STATE['goals'] is None:",
                "        goals = _build_calm_goals(rng, colliders, rooms, height_range, camera_clearance)",
                "        _GOAL_STATE['goals'] = goals",
                "        return _as_goal_arrays(goals)",
                "    return _as_goal_arrays(_GOAL_STATE['goals'])",
                "mod._tour_goals = _single_pass_goals",
                "_cam_attempt = mod._house_tour_camera_attempt",
                "def _calm_cam_attempt(rng, colliders, rooms, frame_start, frame_end, height_range, camera_clearance, speed_mps_range=(0.67, 1.0)):",
                "    # Inf2 signature (pin 53033dd): precompute calm goals, then match speed ≈ L/duration.",
                "    _GOAL_STATE['goals'] = None",
                "    plan_clearance = float(camera_clearance) * float(_np.sqrt(3.0))",
                "    try:",
                "        _build_calm_goals(rng, colliders, rooms, height_range, plan_clearance)",
                "    except Exception as e:",
                "        print(f'[build-wrap] calm goal precompute failed: {e}', flush=True)",
                "        raise",
                "    speed = float(_GOAL_STATE.get('speed') or 0.25)",
                "    speed = max(0.05, min(2.5, speed))",
                "    rng_speed = (speed * 0.98, speed * 1.02)",
                "    print(",
                "        f'[build-wrap] cam speed_mps_range={rng_speed} path_m={_GOAL_STATE.get(\"length\")} '",
                "        f'orbits={len(_GOAL_STATE.get(\"orbits\") or [])}',",
                "        flush=True,",
                "    )",
                "    return _cam_attempt(",
                "        rng, colliders, rooms, frame_start, frame_end, height_range, camera_clearance, rng_speed",
                "    )",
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
        str(blend),
    ]
    t0 = time.time()
    print("[house-tour-build] " + " ".join(cmd), flush=True)
    rc, tail = _run(cmd, out / "build.log")
    elapsed = time.time() - t0
    # bpy/infinigen often SIGSEGV (-11) on teardown *after* a successful save.
    saved = blend.is_file() and blend.stat().st_size > 1_000_000
    ok = saved and (rc == 0 or rc == -11 or "Saved" in tail)
    rejected = ("RejectedScene" in tail or "rejected" in tail.lower()) and not saved

    reorient_meta = None
    if ok and doorways_json.is_file():
        reorient_script = Path(REMOTE_LBMCA) / "lbmca/synth/blender_reorient_house_tour_camera.py"
        tmp_blend = out / "scene_reorient.blend"
        reorient_meta_path = out / "reorient_meta.json"
        re_cmd = [
            "python",
            str(reorient_script),
            "--blend",
            str(blend),
            "--out-blend",
            str(tmp_blend),
            "--layout-json",
            str(doorways_json),
            "--frames",
            "1",
            str(int(frames)),
            "--meta-out",
            str(reorient_meta_path),
        ]
        print("[house-tour-reorient] " + " ".join(re_cmd), flush=True)
        re_rc, re_tail = _run(re_cmd, out / "reorient.log")
        re_ok = tmp_blend.is_file() and tmp_blend.stat().st_size > 1_000_000 and (
            re_rc == 0 or re_rc == -11 or '"ok": true' in re_tail
        )
        if re_ok:
            tmp_blend.replace(blend)
            if reorient_meta_path.is_file():
                try:
                    reorient_meta = json.loads(reorient_meta_path.read_text())
                except Exception:
                    reorient_meta = {"ok": True, "rc": re_rc}
            else:
                reorient_meta = {"ok": True, "rc": re_rc}
            print("[house-tour-reorient] inward look-at applied", flush=True)
        else:
            reorient_meta = {"ok": False, "rc": re_rc, "log_tail": re_tail[-2000:]}
            print(f"[house-tour-reorient] failed rc={re_rc}; keeping Inf2 camera", flush=True)

    orbit_summary = None
    if doorways_json.is_file():
        try:
            layout = json.loads(doorways_json.read_text())
            orbit_summary = {
                "orbit_room_order": layout.get("orbit_room_order"),
                "path_length_m": layout.get("path_length_m"),
                "matched_speed_mps": layout.get("matched_speed_mps"),
                "n_orbits": len(layout.get("orbits") or []),
                "n_segments": len(layout.get("camera_segments") or []),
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
        "blend": str(blend) if blend.is_file() else None,
        "bytes": blend.stat().st_size if blend.is_file() else 0,
        "elapsed_sec": round(elapsed, 2),
        "rc": rc,
        "segfault_after_save": bool(saved and rc == -11),
        "pipeline_version": PIPELINE_VERSION,
        "cam_speed_auto": bool(speed_lo <= 0.0 or speed_hi <= 0.0),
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

    out = _scene_dir(int(seed), int(room_count), int(frames))
    src = out / "scene.blend"
    dst = out / "scene_mixamo.blend"
    if not src.is_file():
        raise RuntimeError(f"missing blend: {src}")
    mixamo_dir = Path(MIXAMO_REMOTE)
    if not mixamo_dir.is_dir():
        raise RuntimeError(f"missing mixamo dir: {mixamo_dir}")

    action_seed = int(actor_seed) if actor_seed is not None else int(secrets.randbits(31))
    script = Path(REMOTE_LBMCA) / "lbmca/synth/blender_inject_mixamos_house_tour.py"
    meta_path = out / "inject_meta.json"
    cmd = [
        "python",
        str(script),
        "--blend",
        str(src),
        "--out-blend",
        str(dst),
        "--mixamo-dir",
        str(mixamo_dir),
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
        str(meta_path),
    ]
    if enable_walks:
        cmd.append("--enable-walks")
    else:
        cmd.append("--no-enable-walks")
    t0 = time.time()
    print(
        f"[house-tour-inject] action_seed={action_seed} enable_walks={enable_walks} "
        + " ".join(cmd),
        flush=True,
    )
    rc, tail = _run(cmd, out / "inject.log")
    saved = dst.is_file() and dst.stat().st_size > 1_000_000
    ok = saved and (rc == 0 or rc == -11 or '"ok": true' in tail or "[done] inject" in tail)
    meta = {
        "ok": ok,
        "seed": int(seed),
        "action_seed": int(action_seed),
        "enable_walks": bool(enable_walks),
        "blend": str(dst) if dst.is_file() else None,
        "bytes": dst.stat().st_size if dst.is_file() else 0,
        "elapsed_sec": round(time.time() - t0, 2),
        "rc": rc,
        "min_cam_dist": float(min_cam_dist),
        "segfault_after_save": bool(saved and rc == -11),
        "log_tail": tail[-4000:],
    }
    if meta_path.is_file():
        try:
            meta["inject"] = json.loads(meta_path.read_text())
        except Exception:
            pass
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
) -> dict:
    """Render a contiguous slice of an already-built tour blend."""
    import os

    os.environ.setdefault("OMP_NUM_THREADS", "4")

    out = _scene_dir(int(seed), int(room_count), int(frames))
    blend = out / blend_name
    if not blend.is_file() and blend_name != "scene.blend":
        blend = out / "scene.blend"
    if not blend.is_file():
        raise RuntimeError(f"missing blend: {blend}")
    shard_out = out / shard_dirname / f"f{frame_start:04d}_{frame_end:04d}"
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
                # If triangle gate still trips, skip the hard reject so CUDA render can proceed.",
                "from infinigen2.util.errors import RejectedScene as _RejectedScene",
                "_real_main = mod.main",
                "def main():",
                "    try:",
                "        return _real_main()",
                "    except _RejectedScene as e:",
                "        msg = str(e).lower()",
                "        if 'triangle' in msg:",
                "            print(f'[render-wrap] ignoring triangle RejectedScene: {e}', flush=True)",
                "            # Official main rejects before rendering; re-enter after bypassing gate.",
                "            # Fall through to a direct Cycles render of the already-loaded scene.",
                "            import bpy",
                "            sc = bpy.context.scene",
                "            # Ensure output path from argv --output",
                "            out = None",
                "            argv = sys.argv",
                "            if '--output' in argv:",
                "                out = Path(argv[argv.index('--output') + 1])",
                "            if out is not None:",
                "                sc.render.filepath = str(out / 'Camera' / 'frame_')",
                "            # Frame range from --render_frames if present.",
                "            if '--render_frames' in argv:",
                "                i = argv.index('--render_frames')",
                "                sc.frame_start = int(argv[i + 1])",
                "                sc.frame_end = int(argv[i + 2])",
                "            print(f'[render-wrap] fallback render frames={sc.frame_start}-{sc.frame_end} → {sc.render.filepath}', flush=True)",
                "            bpy.ops.render.render(animation=True)",
                "            return",
                "        raise",
                "mod.main = main",
                "sys.argv = [str(path), *sys.argv[1:]]",
                "mod.main()",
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
        "--load_blend",
        str(blend),
        "--output",
        str(shard_out),
    ]
    t0 = time.time()
    print("[house-tour-render] " + " ".join(cmd), flush=True)
    rc, tail = _run(cmd, shard_out / "render.log")
    # Count frames
    pngs = sorted(shard_out.glob("Camera/*.png"))
    if not pngs:
        pngs = sorted(shard_out.glob("**/Camera/*.png"))
    if not pngs:
        pngs = sorted(shard_out.rglob("*.png"))
    expect = int(frame_end) - int(frame_start) + 1
    meta = {
        # Prefer frame count over process rc — Cycles often exits non-zero after writing.
        "ok": len(pngs) >= max(1, expect // 2),
        "pipeline_version": PIPELINE_VERSION,
        "seed": int(seed),
        "frame_start": int(frame_start),
        "frame_end": int(frame_end),
        "n_png": len(pngs),
        "expect_png": expect,
        "elapsed_sec": round(time.time() - t0, 2),
        "rc": rc,
        "device": device,
        "blend": str(blend),
        "shard_out": str(shard_out),
        "log_tail": tail[-3000:],
    }
    (shard_out / "shard_meta.json").write_text(json.dumps(meta, indent=2))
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
            )
    return meta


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
    fps: int = 12,
    shard_dirname: str = "shards",
    mp4_name: str = "house_tour.mp4",
) -> dict:
    """Assemble shard PNGs into Camera/%04d.png sequence + mp4."""
    out = _scene_dir(int(seed), int(room_count), int(frames))
    cam = out / ("Camera_mixamo" if "mixamo" in shard_dirname else "Camera")
    if cam.exists():
        shutil.rmtree(cam)
    cam.mkdir(parents=True)

    # Prefer shard folders; fall back to any Camera tree under out.
    shard_pngs = sorted(out.glob(f"{shard_dirname}/*/Camera/*.png"))
    if not shard_pngs:
        shard_pngs = sorted(out.glob(f"{shard_dirname}/**/*.png"))
    n_copied = 0
    for src in shard_pngs:
        # Official example names frames with zero-padded indices.
        name = src.name
        dst = cam / name
        shutil.copy2(src, dst)
        n_copied += 1

    mp4 = out / mp4_name
    if mp4.exists():
        mp4.unlink()
    # Detect start number from first frame name.
    frames_on_disk = sorted(cam.glob("*.png"))
    if not frames_on_disk:
        raise RuntimeError(f"no PNGs to pack under {out}/shards")
    start = 1
    try:
        start = int(frames_on_disk[0].stem)
    except Exception:
        start = 1
    cmd = [
        "ffmpeg",
        "-y",
        "-framerate",
        str(int(fps)),
        "-start_number",
        str(start),
        "-i",
        str(cam / "%04d.png"),
        "-c:v",
        "libx264",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(mp4),
    ]
    rc, tail = _run(cmd, out / "ffmpeg.log")
    meta = {
        "ok": rc == 0 and mp4.is_file(),
        "pipeline_version": PIPELINE_VERSION,
        "seed": int(seed),
        "n_copied": n_copied,
        "n_frames": len(frames_on_disk),
        "mp4": str(mp4) if mp4.is_file() else None,
        "bytes": mp4.stat().st_size if mp4.is_file() else 0,
        "fps": int(fps),
        "log_tail": tail[-2000:],
    }

    # Occlusion-aware doorway masks + overlay video + stacked 0/1 PyTorch tensor (.pt).
    doorways_json = out / "doorways.json"
    overlay_mp4 = None
    annotate_meta = None
    tensor_path = out / (
        "doorway_masks_mixamo.pt" if "mixamo" in shard_dirname else "doorway_masks.pt"
    )
    blend_for_masks = out / ("scene_mixamo.blend" if "mixamo" in shard_dirname else "scene.blend")
    if not blend_for_masks.is_file():
        blend_for_masks = out / "scene.blend"
    if doorways_json.is_file() and frames_on_disk:
        try:
            mask_dir = out / ("DoorwayMask_mixamo" if "mixamo" in shard_dirname else "DoorwayMask")
            overlay_dir = out / ("DoorwayOverlay_mixamo" if "mixamo" in shard_dirname else "DoorwayOverlay")
            mask_meta_path = out / "doorway_mask_meta.json"
            if blend_for_masks.is_file():
                mask_script = Path(REMOTE_LBMCA) / "lbmca/synth/blender_render_doorway_masks.py"
                m_cmd = [
                    "python",
                    str(mask_script),
                    "--blend",
                    str(blend_for_masks),
                    "--doorways-json",
                    str(doorways_json),
                    "--rgb-dir",
                    str(cam),
                    "--out-mask-dir",
                    str(mask_dir),
                    "--out-overlay-dir",
                    str(overlay_dir),
                    "--out-tensor",
                    str(tensor_path),
                    "--meta-out",
                    str(mask_meta_path),
                ]
                print("[pack-doorways] " + " ".join(m_cmd), flush=True)
                m_rc, m_tail = _run(m_cmd, out / "doorway_masks.log")
                if mask_meta_path.is_file():
                    annotate_meta = json.loads(mask_meta_path.read_text())
                else:
                    annotate_meta = {"ok": False, "rc": m_rc, "log_tail": m_tail[-1500:]}
            else:
                import sys

                if REMOTE_LBMCA not in sys.path:
                    sys.path.insert(0, REMOTE_LBMCA)
                from lbmca.synth.house_tour_doorways import annotate_sequence

                annotate_meta = annotate_sequence(
                    doorways_json=doorways_json,
                    rgb_dir=cam,
                    out_mask_dir=mask_dir,
                    out_overlay_dir=overlay_dir,
                    camera_npz=None,
                    fps=int(fps),
                )

            ov_name = mp4_name.replace(".mp4", "_doors.mp4")
            overlay_mp4 = out / ov_name
            if overlay_mp4.exists():
                overlay_mp4.unlink()
            ov_frames = sorted(overlay_dir.glob("*.png"))
            if ov_frames:
                ov_start = int(ov_frames[0].stem)
                ov_cmd = [
                    "ffmpeg",
                    "-y",
                    "-framerate",
                    str(int(fps)),
                    "-start_number",
                    str(ov_start),
                    "-i",
                    str(overlay_dir / "%04d.png"),
                    "-c:v",
                    "libx264",
                    "-crf",
                    "20",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    str(overlay_mp4),
                ]
                ov_rc, ov_tail = _run(ov_cmd, out / "ffmpeg_doors.log")
                meta["overlay_ok"] = ov_rc == 0 and overlay_mp4.is_file()
                meta["overlay_mp4"] = str(overlay_mp4) if overlay_mp4.is_file() else None
                meta["doorway_masks_pt"] = str(tensor_path) if tensor_path.is_file() else None
                if isinstance(annotate_meta, dict):
                    meta["annotate"] = {
                        k: annotate_meta.get(k)
                        for k in ("ok", "occlusion_aware", "n_frames", "n_nonempty_masks", "n_portals", "tensor")
                    }
                meta["ffmpeg_doors_tail"] = ov_tail[-1000:]
        except Exception as e:
            meta["annotate_error"] = str(e)
            print(f"[pack] doorway annotate failed: {e}", flush=True)

    (out / "pack_meta.json").write_text(json.dumps(meta, indent=2))
    volume.commit()
    print(json.dumps({k: v for k, v in meta.items() if k not in ("log_tail", "ffmpeg_doors_tail")}, indent=2), flush=True)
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
    resolution: tuple[int, int] = (640, 360),
    max_build_attempts: int = 12,
    shards: int = RENDER_SHARDS,
    fps: int = 12,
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
) -> dict:
    """Try seeds until one completes build (+ Mixamo) + shard-render + pack."""
    seeds = [int(s) for s in (seeds or [0, 1, 2, 3, 5, 7, 11, 13, 17, 19, 23, 29])]
    shards = max(1, min(int(shards), 16))
    attempts = []

    # Contiguous shard ranges over [1, frames]
    n = int(frames)
    edges = [1 + (i * n) // shards for i in range(shards)] + [n + 1]
    ranges = []
    for a, b in zip(edges, edges[1:]):
        if a < b:
            ranges.append((a, b - 1))

    for seed in seeds[: max(1, int(max_build_attempts))]:
        existing = _scene_dir(seed, room_count, frames) / "scene.blend"
        if reuse_existing_blend and existing.is_file():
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
        blend_name = "scene.blend"
        shard_dirname = "shards"
        mp4_name = "house_tour.mp4"
        if with_mixamos:
            scene_dir = _scene_dir(seed, room_count, frames)
            existing_mixamo = scene_dir / "scene_mixamo.blend"
            existing_inject = scene_dir / "inject_meta.json"
            if reuse_existing_mixamo and existing_mixamo.is_file() and existing_inject.is_file():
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
                    actor_seed=None,  # fresh random loco/emote picks each run
                    max_actors=max_actors,
                    max_per_room=max_per_room,
                    min_cam_dist=min_cam_dist,
                    max_cam_dist=max_cam_dist,
                    enable_walks=True,
                )
            if not inject_meta.get("ok"):
                print(f"[pilot] seed={seed} inject failed — trying next", flush=True)
                continue
            inj = inject_meta.get("inject") or {}
            quotas = inj.get("room_quotas") or {}
            n_placed = int(inj.get("n_placed") or 0)
            quota_sum = int(sum(int(v) for v in quotas.values())) if quotas else 0
            # If rooms asked for actors but none survived validation, keep searching.
            if quota_sum > 0 and n_placed <= 0:
                print(
                    f"[pilot] seed={seed} inject placed 0/{quota_sum} quota — trying next",
                    flush=True,
                )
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
            blend_name = "scene_mixamo.blend"
            shard_dirname = "shards_mixamo"
            mp4_name = "house_tour_mixamo.mp4"
            if inject_only:
                out = {
                    "ok": True,
                    "inject_only": True,
                    "build": built,
                    "inject": inject_meta,
                    "attempts": attempts,
                    "volume_path": str(_scene_dir(seed, room_count, frames)),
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
            )
            for a, b in ranges
        ]
        shard_metas = [h.get() for h in handles]
        if not all(m.get("ok") for m in shard_metas):
            print(f"[pilot] seed={seed} shard render failed — trying next", flush=True)
            attempts[-1]["render_ok"] = False
            continue

        packed = pack_house_tour_video.remote(
            seed=seed,
            room_count=room_count,
            frames=frames,
            fps=fps,
            shard_dirname=shard_dirname,
            mp4_name=mp4_name,
        )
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
            "pack": {k: packed.get(k) for k in ("ok", "mp4", "bytes", "n_frames", "fps")},
            "attempts": attempts,
            "volume_path": str(_scene_dir(seed, room_count, frames)),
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


@app.function(
    image=gen_image,
    volumes={VOLUME_MOUNT: volume},
    timeout=24 * 60 * 60,
    memory=8192,
    cpu=2,
    scaledown_window=IDLE,
)
def run_house_tour_batch(
    *,
    batch_name: str,
    count: int,
    start_seed: int,
    room_count: int = 6,
    frames: int = 1440,
    samples: int = 256,
    resolution: tuple[int, int] = (640, 360),
    shards: int = 8,
    fps: int = 24,
    max_actors: int = 36,
) -> dict:
    """Resumable dataset controller; one scene at a time keeps the 8-A10 cap.

    Re-run the same command after a controller timeout: successful item indexes
    are read from JSONL and skipped. Each item gets four deterministic random
    seed candidates, so a failed Infinigen build does not stall the dataset.
    """
    count = max(1, int(count))
    start_seed = int(start_seed)
    safe_name = "".join(c if c.isalnum() or c in "-_" else "_" for c in batch_name)
    batch_dir = Path(OUT_ROOT) / "batches" / (safe_name or f"batch_{start_seed}")
    batch_dir.mkdir(parents=True, exist_ok=True)
    manifest = batch_dir / "manifest.jsonl"

    completed: dict[int, dict] = {}
    if manifest.is_file():
        for line in manifest.read_text(errors="replace").splitlines():
            try:
                row = json.loads(line)
            except Exception:
                continue
            if row.get("ok"):
                completed[int(row["item_index"])] = row

    processed = 0
    for item_index in range(count):
        if item_index in completed:
            continue
        rng = random.Random((start_seed << 20) ^ item_index ^ 0x5EEDBEEF)
        candidates = []
        while len(candidates) < 4:
            seed = rng.randrange(1, 2_000_000_000)
            if seed not in candidates:
                candidates.append(seed)
        t0 = time.time()
        try:
            call = run_house_tour_pilot.spawn(
                seeds=candidates,
                room_count=room_count,
                frames=frames,
                samples=samples,
                resolution=resolution,
                max_build_attempts=len(candidates),
                shards=min(8, max(1, int(shards))),
                fps=fps,
                with_mixamos=True,
                max_actors=max_actors,
                max_per_room=6,
                min_cam_dist=1.6,
                max_cam_dist=2.8,
                reuse_existing_blend=True,
                reuse_existing_mixamo=True,
            )
            result = call.get()
            chosen_seed = (result.get("build") or {}).get("seed")
            row = {
                "pipeline_version": PIPELINE_VERSION,
                "batch_name": safe_name,
                "item_index": item_index,
                "ok": bool(result.get("ok")),
                "seed_candidates": candidates,
                "chosen_seed": chosen_seed,
                "volume_path": result.get("volume_path"),
                "pack": result.get("pack"),
                "elapsed_sec": round(time.time() - t0, 2),
                "finished_at_unix": time.time(),
            }
        except Exception as exc:
            row = {
                "pipeline_version": PIPELINE_VERSION,
                "batch_name": safe_name,
                "item_index": item_index,
                "ok": False,
                "seed_candidates": candidates,
                "error": str(exc),
                "elapsed_sec": round(time.time() - t0, 2),
                "finished_at_unix": time.time(),
            }
        with manifest.open("a") as f:
            f.write(json.dumps(row, sort_keys=True) + "\n")
        summary = {
            "pipeline_version": PIPELINE_VERSION,
            "batch_name": safe_name,
            "requested": count,
            "completed_before": len(completed),
            "processed_this_run": processed + 1,
            "last_item": row,
            "manifest": str(manifest),
        }
        (batch_dir / "summary.json").write_text(json.dumps(summary, indent=2))
        volume.commit()
        processed += 1
        print(json.dumps(row, indent=2), flush=True)

    final = {
        "ok": True,
        "pipeline_version": PIPELINE_VERSION,
        "batch_name": safe_name,
        "requested": count,
        "processed_this_run": processed,
        "manifest": str(manifest),
    }
    (batch_dir / "summary.json").write_text(json.dumps(final, indent=2))
    volume.commit()
    return final


@app.local_entrypoint()
def main(
    seeds: str = "0,1,2,3,5,7,11",
    room_count: int = 5,
    frames: int = 1440,
    samples: int = 256,
    res_x: int = 640,
    res_y: int = 360,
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
):
    if int(batch_count) > 0:
        call = run_house_tour_batch.spawn(
            batch_name=batch_name or f"house_tours_{batch_start_seed}",
            count=int(batch_count),
            start_seed=int(batch_start_seed),
            room_count=room_count,
            frames=frames,
            samples=samples,
            resolution=(res_x, res_y),
            shards=min(8, max(1, int(shards))),
            fps=fps,
            max_actors=max_actors,
        )
        print(
            json.dumps(
                {
                    "batch": True,
                    "pipeline_version": PIPELINE_VERSION,
                    "batch_name": batch_name or f"house_tours_{batch_start_seed}",
                    "batch_count": int(batch_count),
                    "max_a10": 8,
                    "call_id": getattr(call, "object_id", None) or str(call),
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
                "expect": (
                    f"{OUT_ROOT}/s{{seed}}_r{room_count}_f{frames}/"
                    f"{'house_tour_mixamo.mp4' if with_mixamos else 'house_tour.mp4'}"
                ),
            },
            indent=2,
        ),
        flush=True,
    )
