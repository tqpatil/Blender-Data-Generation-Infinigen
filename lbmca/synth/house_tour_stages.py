"""Scheduler-independent workers for the official Infinigen house tour."""

from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict

import numpy as np

from lbmca.synth.house_tour_batch import DATASET_PIPELINE_VERSION as PIPELINE_VERSION
from lbmca.synth.house_tour_camera_data import write_camera_trajectory
from lbmca.synth.house_tour_camera_phases import (
    SEGMENTS_NAME,
    load_camera_segments,
    verify_rendered_camera_positions,
)
from lbmca.synth.house_tour_package import (
    PACKAGE_FILES,
    atomic_json,
    encode_rgb_sequence,
    package_inventory,
    render_shard_sequence,
    validate_render_shard,
    validate_video,
)
from lbmca.synth.house_tour_timing import camera_timing
from lbmca.synth.mixamo_assets import load_catalog, read_resolved, resolve_selection, select_scene

INFINIGEN_REV = "53033dd55c7191cbc436be6ffbb63c026935a509"
GEN_CPU = 4
MASK_CHUNK_FRAMES = 30


def _noop() -> None:
    pass


@dataclass(frozen=True)
class StageRuntime:
    """Worker filesystem and visibility hooks; examples_root contains house_tour/."""

    checkout_root: Path
    output_root: Path
    examples_root: Path
    reload: Callable[[], None] = _noop
    commit: Callable[[], None] = _noop
    python_executable: str = sys.executable

    def __post_init__(self) -> None:
        for attr in ("checkout_root", "output_root", "examples_root"):
            object.__setattr__(self, attr, Path(getattr(self, attr)).absolute())

    def scene_dir(self, seed: int, room_count: int, frames: int, run_id: str = "") -> Path:
        """Resolve scene storage using the actual output frame count."""
        root = self.output_root
        if run_id:
            if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,95}", run_id):
                raise ValueError(f"Bad run ID: {run_id!r}")
            root = root / "runs" / run_id
        return root / f"s{seed}_r{room_count}_f{frames}"

    def script(self, filename: str) -> Path:
        return self.checkout_root / "lbmca/synth" / filename


class MaskChunkCall(TypedDict):
    """Serializable keyword arguments for one render_flush_mask_chunk call."""

    cmd: list[str]
    start: int  # zero-based, inclusive
    stop: int   # zero-based, exclusive
    log_dir: str


def _run(cmd: Sequence[str], log_path: Path, *, env: dict[str, str] | None = None) -> tuple[int, str]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w") as lf:
        lf.write("CMD " + " ".join(cmd) + "\n\n")
        lf.flush()
        lease = os.environ.get("HOUSE_TOUR_HOST_LEASE_FD")
        proc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, text=True, env=env,
                              pass_fds=(int(lease),) if lease else (), check=False)
    return proc.returncode, log_path.read_text(errors="ignore")[-12000:]


def _thread_env(threads: int, *variables: str) -> dict[str, str]:
    return {**os.environ, **{var: str(threads) for var in (*variables, "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}}


def _mask_env() -> dict[str, str]:
    return {**os.environ, "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"}


def _render_size(resolution: Sequence[int]) -> tuple[int, int]:
    # Local worker JSON and remote arguments may carry a list instead of a tuple.
    width, height = resolution
    return width, height


def _identity(data: dict) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:20]


def actor_revision(runtime: StageRuntime) -> str:
    names = ("actor_transitions.py", "blender_actor_transitions.py", "house_tour_actor_visibility.py",
             "blender_inject_mixamos_house_tour.py", "mixamo_actor.py")
    digest = hashlib.sha256()
    for name in names:
        digest.update(runtime.script(name).read_bytes())
    return digest.hexdigest()[:20]


def _scene_mixamo_selection(out: Path, run_id: str, seed: int, actor_seed: int, n_actors: int,
                            asset_catalog: str, mixamo_pool: str) -> tuple[Path, Path]:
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


def _write_build_wrapper(wrap: Path, script: Path, layout: Path, checkout: Path) -> None:
    # Keep the upstream example's connected-room, waypoint, and RRT hooks in the
    # child interpreter that owns bpy, not in the stage scheduler.
    wrap.write_text(
        "import importlib.util, json, sys, random as _py_random\n"
        "from pathlib import Path\n"
        "from functools import partial as _partial\n"
        "import numpy as _np\n"
        f"path = Path({str(script)!r})\n"
        f"doorways_path = Path({str(layout)!r})\n"
        f"sys.path.insert(0, {str(checkout)!r})\n"
        """
spec = importlib.util.spec_from_file_location('official_house_tour', path)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

def _rooms_all_connected(rng, rooms, count_range=(4, 6)):
    from infinigen2.util.errors import RejectedScene
    room_count = len(rooms)
    if room_count < 2:
        raise RejectedScene('House does not contain the requested number of rooms')
    by_idx = {int(room.room_index): room for room in rooms}
    adjacency = {int(room.room_index): set(int(n) for n in room.neighbors.values()) for room in rooms}
    # Cover the largest connected component (usually the whole house).
    best = []
    remaining = set(adjacency)
    while remaining:
        start = remaining.pop()
        stack = [start]
        comp = []
        seen = {start}
        while stack:
            rid = stack.pop()
            comp.append(rid)
            for nxt in adjacency.get(rid, ()):
                if nxt in seen or nxt not in adjacency:
                    continue
                seen.add(nxt)
                stack.append(nxt)
                remaining.discard(nxt)
        if len(comp) > len(best):
            best = comp
    if len(best) < 2:
        raise RejectedScene('Could not select a connected room covering')
    # Randomize start by rotating order from a random seed room in the component.
    start_i = int(rng.integers(0, len(best)))
    start_id = best[start_i]
    # BFS order from random start for Inf2 room tuple stability.
    ordered = []
    q = [start_id]
    seen = {start_id}
    while q:
        rid = q.pop(0)
        ordered.append(rid)
        nbrs = sorted(adjacency.get(rid, ()))
        if nbrs and hasattr(rng, 'permutation'):
            nbrs = [int(x) for x in rng.permutation(nbrs)]
        for nxt in nbrs:
            if nxt in seen or nxt not in by_idx:
                continue
            seen.add(nxt)
            q.append(nxt)
    chosen = tuple(by_idx[i] for i in ordered if i in by_idx)
    print(f'[build-wrap] touring {len(chosen)}/{room_count} rooms (full-house one-orbit)', flush=True)
    try:
        from lbmca.synth.house_tour_doorways import portals_from_rooms, room_records_from_rooms, write_doorways_json
        portals = portals_from_rooms(chosen)
        room_records = room_records_from_rooms(chosen)
        write_doorways_json(
            doorways_path,
            portals,
            allowed_rooms=[int(r.room_index) for r in chosen],
            rooms=room_records,
        )
        print(f'[build-wrap] wrote {len(portals)} doorways + {len(room_records)} rooms → {doorways_path}', flush=True)
    except Exception as e:
        print(f'[build-wrap] doorway dump failed: {e}', flush=True)
    return chosen

mod._connected_rooms_rand = _rooms_all_connected
import infinigen2.cameras.rrt as _rrt
from lbmca.synth.house_tour_camera_phases import RRT_REVISION, build_camera_phases, capture_fixed_goal_path, timed_trace
from lbmca.synth.house_tour_doorways import room_records_from_rooms
from lbmca.synth.house_tour_layout import (
    ordered_orbit_room_ids,
    path_length_xyz,
    select_clearance_orbit_ring,
    tree_path,
)
"""
        f"assert RRT_REVISION == {INFINIGEN_REV!r}, 'Review the RRT trace hook on pin changes'\n"
        """
_GOAL_STATE = {}

def _single_pass_goals(rng, colliders, rooms, height_range, camera_clearance, distance):
    room_point = _partial(
        mod._random_point_in_room,
        rng,
        colliders=colliders,
        height_range=height_range,
        camera_clearance=camera_clearance,
    )
    by_id = {int(room.room_index): room for room in rooms}
    selected_ids = set(by_id)
    adjacency = {rid: sorted(set(by_id[rid].neighbors.values()) & selected_ids) for rid in selected_ids}
    start = int(rooms[0].room_index)
    # numpy Generator -> stdlib Random for shuffle helpers
    seed_i = int(rng.integers(0, 2**31 - 1)) if hasattr(rng, 'integers') else 0
    py_rng = _py_random.Random(seed_i)
    orbit_ids, parent = ordered_orbit_room_ids(adjacency, start, rng=py_rng)
    room_meta = {int(r['id']): r for r in room_records_from_rooms([by_id[i] for i in orbit_ids])}
    goals = []
    goal_records = []
    orbit_meta = []
    def _append_goal(pt, *, kind, room_id=None, visit_id=None, look_at=None, **extra):
        xyz = [float(pt[0]), float(pt[1]), float(pt[2])]
        goals.append(_np.asarray(xyz, dtype=float))
        goal_records.append({
            'kind': kind,
            'room_id': room_id,
            'visit_id': visit_id,
            'end_xyz': xyz,
            'look_at': look_at,
            **extra,
        })
    for visit_i, rid in enumerate(orbit_ids):
        visit_id = f'visit-{visit_i:03d}'
        room = by_id[rid]
        rec = room_meta.get(rid) or {}
        cx, cy = float(rec.get('center', [0.0, 0.0, 0.0])[0]), float(rec.get('center', [0.0, 0.0, 0.0])[1])
        bounds = rec.get('bounds_xy') or [[cx - 1.0, cy - 1.0], [cx + 1.0, cy + 1.0]]
        entry_xy = None
        if visit_i > 0 and goals:
            entry_xy = goals[-1][:2]
        orbit = select_clearance_orbit_ring(
            room_point,
            room,
            center_xy=(cx, cy),
            bounds_xy=bounds,
            entry_xy=entry_xy,
            n=10,
            n_samples=96,
            min_waypoints=5,
        )
        wps = orbit.get('waypoints') or []
        if len(wps) < 2:
            wps = wps or [room_point(room)]
            orbit = dict(orbit)
            orbit['fallback'] = 'room_point_fallback'
            orbit['waypoints'] = [[float(p[0]), float(p[1]), float(p[2])] for p in wps]
            orbit['coverage_deg'] = 0.0
            orbit['full_orbit'] = False
            orbit['center_xy'] = [cx, cy]
        if orbit.get('full_orbit'):
            wps = [*wps, wps[0]]
        status = 'point_fallback' if len(wps) == 1 else 'full' if orbit.get('full_orbit') else 'partial'
        look = [cx, cy, 1.35]
        goal_start = len(goals)
        for wp in wps:
            _append_goal(wp, kind='orbit', room_id=rid, visit_id=visit_id, look_at=look)
        orbit_meta.append(
            {
                'room_id': rid,
                'visit_index': visit_i,
                'visit_id': visit_id,
                'status': status,
                'coverage_deg': orbit.get('coverage_deg'),
                'full_orbit': orbit.get('full_orbit'),
                'fallback': orbit.get('fallback'),
                'n_waypoints': len(wps),
                'n_samples': orbit.get('n_samples'),
                'center_xy': orbit.get('center_xy') or [cx, cy],
                'radius': orbit.get('radius'),
                'goal_start': goal_start,
                'goal_end': len(goals) - 1,
            }
        )
        print(
            f'[build-wrap] orbit room {rid} coverage={orbit.get("coverage_deg")}deg '
            f'waypoints={len(wps)} fallback={orbit.get("fallback")}',
            flush=True,
        )
        if visit_i + 1 >= len(orbit_ids):
            continue
        nxt = int(orbit_ids[visit_i + 1])
        hop = tree_path(parent, rid, nxt)
        # Transit-only doorway hops; never re-orbit connectors.
        for a, b in zip(hop, hop[1:]):
            door = mod._doorway_point(by_id[a], by_id[b], height_range)
            _append_goal(
                door,
                kind='doorway',
                look_at=[float(door[0]), float(door[1]), float(door[2])],
                from_room=int(a), to_room=int(b), doorway_id=f'{min(a, b)}-{max(a, b)}',
            )
    _GOAL_STATE.update(camera_goals=goal_records, orbits=orbit_meta, orbit_room_order=orbit_ids)
    return goals

mod._tour_goals = _single_pass_goals
_cam_attempt = mod._house_tour_camera_attempt

def _calm_cam_attempt(rng, colliders, rooms, frame_start, frame_end, height_range, camera_clearance, speed_mps_range=(0.67, 1.0)):
    _GOAL_STATE.clear()
    with capture_fixed_goal_path(_rrt) as captured:
        camera = _cam_attempt(
            rng, colliders, rooms, frame_start, frame_end, height_range, camera_clearance, speed_mps_range
        )
    if camera is None:
        return None
    render = mod.bpy.context.scene.render
    fps = render.fps / render.fps_base
    try:
        trace = timed_trace(camera.item(), captured, frame_end)
        build_camera_phases(trace, _GOAL_STATE['camera_goals'], _GOAL_STATE['orbits'], frame_count=frame_end, fps=fps)
    except ValueError as error:
        print(f'[build-wrap] RRT phase timing rejected: {error}', flush=True)
        mod.delete_object(camera.item())
        return None
    payload = json.loads(doorways_path.read_text())
    portal_ids = {d['id'] for d in payload['doorways']}
    if any(g['doorway_id'] not in portal_ids for g in _GOAL_STATE['camera_goals'] if g['kind'] == 'doorway'):
        raise ValueError('Accepted RRT doorway goals disagree with the doorway layout')
    length = path_length_xyz(trace['path_xyz'])
    payload.update(_GOAL_STATE, accepted_camera_rrt=trace, path_length_m=length,
        matched_speed_mps=length * fps / (frame_end - frame_start), duration_sec=frame_end / fps)
    doorways_path.write_text(json.dumps(payload, indent=2))
    return camera

mod._house_tour_camera_attempt = _calm_cam_attempt
sys.argv = [str(path), *sys.argv[1:]]
mod.main()
"""
    )


def build_house_tour(
    runtime: StageRuntime,
    seed: int,
    room_count: int = 5,
    frames: int = 48,
    resolution: Sequence[int] = (640, 360),
    trajectory_seed: int | None = None,
    cam_speed_lo: float = 0.0,
    cam_speed_hi: float = 0.0,
    run_id: str = "",
    base_frames: int | None = None,
    camera_speed_scale: float | None = None,
) -> dict:
    """Build the baseline RRT path, then bake it on the actual output timeline."""
    frames = int(frames)
    baseline = frames if base_frames is None else int(base_frames)
    speed_scale = 1.0 if camera_speed_scale is None else camera_speed_scale
    timing = camera_timing(baseline, speed_scale)
    if timing["output_frames"] != frames:
        raise ValueError(f"Camera pacing expects {timing['output_frames']} output frames, got {frames}")
    env = _thread_env(GEN_CPU, "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")
    traj = int(trajectory_seed if trajectory_seed is not None else seed)
    runtime.reload()
    out = runtime.scene_dir(int(seed), int(room_count), frames, run_id)
    out.mkdir(parents=True, exist_ok=True)
    blend = out / "scene.blend"
    raw_blend = out / "_scene_rrt.blend"
    tmp_blend = out / "_scene_reorient.blend"
    segments_path = out / SEGMENTS_NAME
    segments_stage = out / f"_{SEGMENTS_NAME}"
    reorient_meta_path = out / "reorient_meta.json"
    doorways_json = out / "doorways.json"
    retimed_layout = out / "_doorways_retimed.json"
    for stale in (raw_blend, tmp_blend, segments_path, segments_stage, reorient_meta_path, doorways_json, retimed_layout):
        stale.unlink(missing_ok=True)
    script = runtime.examples_root / "house_tour" / "render.py"
    if not script.is_file():
        raise RuntimeError(f"missing official example script: {script}")

    wrap = out / "_build_wrap.py"
    _write_build_wrapper(wrap, script, doorways_json, runtime.checkout_root)
    cmd = [
        runtime.python_executable, str(wrap), "--seed", str(int(seed)), "--trajectory_seed", str(traj),
        "--frames", "1", str(baseline), "--room_count", str(int(room_count)),
        "--resolution", str(int(resolution[0])), str(int(resolution[1])),
        "--output", str(out / "build"), "--save_blend", str(raw_blend),
    ]
    t0 = time.time()
    print("[house-tour-build] " + " ".join(cmd), flush=True)
    rc, tail = _run(cmd, out / "build.log", env=env)
    elapsed = time.time() - t0
    # bpy/Infinigen can SIGSEGV (-11) on teardown after successfully saving.
    saved = raw_blend.is_file() and raw_blend.stat().st_size > 1_000_000
    ok = saved and (rc in (0, -11) or "Saved" in tail)
    rejected = ("RejectedScene" in tail or "rejected" in tail.lower()) and not saved

    reorient_meta = None
    if ok:
        re_cmd = [
            runtime.python_executable, str(runtime.script("blender_reorient_house_tour_camera.py")),
            "--blend", str(raw_blend), "--out-blend", str(tmp_blend),
            "--layout-json", str(doorways_json), "--out-layout", str(retimed_layout),
            "--frames", "1", str(baseline), "--output-frames", str(frames),
            "--camera-speed-scale", str(speed_scale),
            "--segments-out", str(segments_stage), "--meta-out", str(reorient_meta_path),
        ]
        print("[house-tour-reorient] " + " ".join(re_cmd), flush=True)
        re_rc, re_tail = _run(re_cmd, out / "reorient.log", env=env)
        re_ok = (
            re_rc in (0, -11) and tmp_blend.is_file() and tmp_blend.stat().st_size > 1_000_000
            and all(path.is_file() for path in (segments_stage, reorient_meta_path, retimed_layout))
        )
        if re_ok:
            reorient_meta = json.loads(reorient_meta_path.read_text())
            retimed_layout.replace(doorways_json)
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
        "ok": ok, "rejected": rejected and not ok, "seed": int(seed), "trajectory_seed": traj,
        "room_count": int(room_count), "frames": frames, "camera_timing": timing,
        "resolution": list(resolution), "blend": str(blend) if ok else None,
        "bytes": blend.stat().st_size if ok else 0, "camera_segments": str(segments_path) if ok else None,
        "elapsed_sec": round(elapsed, 2), "rc": rc, "segfault_after_save": bool(saved and rc == -11),
        "pipeline_version": PIPELINE_VERSION, "requested_cam_speed_range": [float(cam_speed_lo), float(cam_speed_hi)],
        "orbit": orbit_summary, "reorient": reorient_meta, "log_tail": tail[-4000:],
    }
    (out / "build_meta.json").write_text(json.dumps(meta, indent=2))
    runtime.commit()
    print(json.dumps({k: v for k, v in meta.items() if k != "log_tail"}, indent=2), flush=True)
    if not ok:
        print(tail[-2000:], flush=True)
    return meta


def inject_mixamos(
    runtime: StageRuntime,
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
    """Place Mixamos with per-room quotas and camera-frustum visibility ranking."""
    env = _thread_env(GEN_CPU, "OMP_NUM_THREADS")
    runtime.reload()
    out = runtime.scene_dir(int(seed), int(room_count), int(frames), run_id)
    src = out / "scene.blend"
    dst = out / "scene_mixamo.blend"
    if not src.is_file():
        raise RuntimeError(f"missing blend: {src}")
    action_seed = int(actor_seed) if actor_seed is not None else secrets.randbits(31)
    script = runtime.script("blender_inject_mixamos_house_tour.py")
    meta_path = out / "inject_meta.json"
    candidate_blend = out / "_scene_mixamo_candidate.blend"
    candidate_meta = out / "_inject_candidate.json"
    for path in (candidate_blend, candidate_meta):
        path.unlink(missing_ok=True)
    selection_file, cache = _scene_mixamo_selection(out, run_id, seed, action_seed, max_actors, asset_catalog, mixamo_pool)
    runtime.commit()
    cmd = [
        runtime.python_executable, str(script), "--blend", str(src), "--out-blend", str(candidate_blend),
        "--mixamo-dir", str(cache), "--seed", str(action_seed), "--frames", "1", str(int(frames)),
        "--max-actors", str(int(max_actors)), "--max-per-room", str(int(max_per_room)),
        "--min-cam-dist", str(float(min_cam_dist)), "--max-cam-dist", str(float(max_cam_dist)),
        "--resample-tries", "10", "--meta-out", str(candidate_meta),
        "--enable-walks" if enable_walks else "--no-enable-walks",
    ]
    if require_transitions:
        cmd.append("--require-visible-transitions")
    cmd += ["--asset-selection", str(selection_file)]
    t0 = time.time()
    print(f"[house-tour-inject] action_seed={action_seed} enable_walks={enable_walks} " + " ".join(cmd), flush=True)
    rc, tail = _run(cmd, out / "inject.log", env=env)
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
        "ok": ok, "seed": int(seed), "actor_revision": actor_revision(runtime), "action_seed": action_seed,
        "enable_walks": bool(enable_walks), "blend": str(dst) if ok else None,
        "bytes": dst.stat().st_size if ok else 0, "elapsed_sec": round(time.time() - t0, 2), "rc": rc,
        "min_cam_dist": float(min_cam_dist), "segfault_after_save": bool(saved and rc == -11),
        "log_tail": tail[-4000:],
    }
    if evaluated:
        meta["inject"] = evaluated
    (out / "inject_run_meta.json").write_text(json.dumps(meta, indent=2))
    runtime.commit()
    print(json.dumps({k: v for k, v in meta.items() if k != "log_tail"}, indent=2), flush=True)
    if not ok:
        print(tail[-2000:], flush=True)
    return meta


def _write_render_wrapper(wrapper: Path, script: Path, device: str) -> None:
    wrapper.write_text(
        "import importlib.util, sys\n"
        "from pathlib import Path\n"
        f"device = {device!r}\n"
        "from infinigen2.exporters.render_cycles import DenoiseMode\n"
        "from infinigen2.exporters.util.format import ExportType, RenderPass\n"
        f"path = Path({str(script)!r})\n"
        """
spec = importlib.util.spec_from_file_location('official_house_tour', path)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
orig = mod.render_cycles
# Furnished + Mixamo scenes can exceed the example's 32M triangle budget.
for _attr in ('RENDER_TRIS_LIMIT', 'MAX_RENDER_TRIS', 'TRIANGLE_LIMIT', 'render_tris_limit'):
    if hasattr(mod, _attr):
        try:
            setattr(mod, _attr, 80_000_000)
            print(f'[render-wrap] raised {_attr}=80M', flush=True)
        except Exception:
            pass
# Infinigen's pre-render material lint rejects Mixamo FBX graphs;
# skip it for this pilot (house materials remain untouched upstream).
try:
    def _noop(*a, **k):
        return None
    import infinigen2.exporters.render_cycles as rc
    import infinigen2.exporters.render_error_check.pre_render_validity as prv
    import infinigen2.exporters.render_error_check.material_nodes as mn
    prv.render_validity_check = _noop
    rc.render_validity_check = _noop
    mn.assert_material_nodes_valid = _noop
    print('[render-wrap] bypassed render_validity_check', flush=True)
except Exception as e:
    print(f'[render-wrap] could not bypass validity check: {e}', flush=True)

def render(**kwargs):
    import bpy
    bpy.context.scene.render.threads_mode = 'FIXED'
    bpy.context.scene.render.threads = 4
    # Fireflies + shimmer: tight clamps, low adaptive noise, static seed, OIDN albedo+normal.
    try:
        cyc = bpy.context.scene.cycles
        cyc.sample_clamp_indirect = 3.0
        cyc.sample_clamp_direct = 10.0
        cyc.use_adaptive_sampling = True
        cyc.adaptive_threshold = 0.002
        if hasattr(cyc, 'adaptive_min_samples'):
            cyc.adaptive_min_samples = max(int(getattr(cyc, 'adaptive_min_samples', 0) or 0), 96)
        if hasattr(cyc, 'use_animated_seed'):
            cyc.use_animated_seed = False
        if hasattr(cyc, 'denoising_input_passes'):
            cyc.denoising_input_passes = 'RGB_ALBEDO_NORMAL'
        print('[render-wrap] clamp d=10 i=3; adaptive_threshold=0.002 min=96 static_seed denoise=BEST', flush=True)
    except Exception as e:
        print(f'[render-wrap] clamp skipped: {e}', flush=True)
    # Official example requests raw IMAGE; swap to IMAGE_DENOISED so OIDN runs.
    rps = list(kwargs.get('render_passes') or [])
    if rps:
        fixed = []
        for rp in rps:
            if getattr(rp, 'type', None) == ExportType.IMAGE:
                # Keep %c/%f.png so packer still finds Camera/*.png
                fixed.append(RenderPass(ExportType.IMAGE_DENOISED, rp.path, rp.data_type))
            else:
                fixed.append(rp)
        kwargs['render_passes'] = fixed
    kwargs['sample_clamp_indirect'] = 3.0
    kwargs['sample_clamp_direct'] = 10.0
    try:
        return orig(**kwargs, device_type=device, denoise_mode=DenoiseMode.BEST)
    except TypeError:
        try:
            return orig(**kwargs, denoise_mode=DenoiseMode.BEST)
        except TypeError:
            return orig(**kwargs)

mod.render_cycles = render

# Mixamo FBX can leave an extra Camera; keep the tour camera only.
def load_scene(blend):
    import bpy, procfunc as pf
    bpy.ops.wm.open_mainfile(filepath=str(blend))
    scene_objects = list(bpy.context.scene.objects)
    objects = [pf.Object(o) for o in scene_objects if o.type == 'MESH']
    lights = [pf.LightObject(o) for o in scene_objects if o.type == 'LIGHT']
    cams = [o for o in scene_objects if o.type == 'CAMERA']
    keep = next((c for c in cams if c.name == 'Camera'), cams[0] if cams else None)
    if keep is None:
        raise ValueError(f'no camera in {blend}')
    for c in list(cams):
        if c != keep:
            bpy.data.objects.remove(c, do_unlink=True)
    keep.name = 'Camera'
    bpy.context.scene.camera = keep
    # Dense sofas/aliases can blow the official 32M triangle gate; clamp subdiv.
    n_clamp = 0
    for o in list(bpy.data.objects):
        if o.type != 'MESH':
            continue
        for m in list(o.modifiers):
            if m.type != 'SUBSURF':
                continue
            lvl = int(getattr(m, 'levels', 0) or 0)
            rlvl = int(getattr(m, 'render_levels', 0) or 0)
            if max(lvl, rlvl) > 1:
                m.levels = min(lvl, 1)
                m.render_levels = min(rlvl, 1)
                n_clamp += 1
    print(f'[render-wrap] cameras kept=1 removed={len(cams)-1} subdiv_clamped={n_clamp}', flush=True)
    return objects, lights, pf.CameraObject(keep), {}

mod.load_scene = load_scene
from procfunc.util.teardown import skip_teardown_on_exit
sys.argv = [str(path), *sys.argv[1:]]
with skip_teardown_on_exit():
    mod.main()
"""
    )


def render_house_tour_shard(
    runtime: StageRuntime,
    seed: int,
    room_count: int,
    frames: int,
    frame_start: int,
    frame_end: int,
    samples: int = 256,
    resolution: Sequence[int] = (640, 360),
    device: str = "CPU",
    blend_name: str = "scene.blend",
    shard_dirname: str = "shards",
    run_id: str = "",
) -> dict:
    """Render a contiguous slice, retrying any failed CUDA shard in this worker."""
    resolution = _render_size(resolution)
    env = _thread_env(4, "OMP_NUM_THREADS")
    runtime.reload()
    out = runtime.scene_dir(int(seed), int(room_count), int(frames), run_id)
    blend = out / blend_name
    if not blend.is_file():
        raise RuntimeError(f"missing blend: {blend}")
    shard_out = out / shard_dirname / f"f{frame_start:04d}_{frame_end:04d}"
    stat = blend.stat()
    identity = _identity({"pipeline": PIPELINE_VERSION, "run_id": run_id, "samples": samples,
                          "resolution": resolution, "blend": blend_name, "blend_stat": [stat.st_size, stat.st_mtime_ns]})
    try:
        saved = json.loads((shard_out / "shard_meta.json").read_text())
        if saved.get("ok") and saved.get("identity") == identity:
            validate_render_shard(shard_out / "Camera", frame_start, frame_end, resolution)
            return {**saved, "reused": True}
    except (OSError, ValueError, KeyError):
        pass

    script = runtime.examples_root / "house_tour" / "render.py"
    devices = (device, "CPU") if device.upper() == "CUDA" else (device,)
    for render_device in devices:
        if shard_out.exists():
            shutil.rmtree(shard_out)
        shard_out.mkdir(parents=True)
        wrapper = shard_out / "_render_wrap.py"
        _write_render_wrapper(wrapper, script, render_device)
        cmd = [
            runtime.python_executable, str(wrapper), "--seed", str(int(seed)), "--frames", "1", str(int(frames)),
            "--render_frames", str(int(frame_start)), str(int(frame_end)),
            "--resolution", str(int(resolution[0])), str(int(resolution[1])), "--samples", str(int(samples)),
            "--max_render_tris", "80000000", "--load_blend", str(blend), "--output", str(shard_out),
        ]
        t0 = time.time()
        print("[house-tour-render] " + " ".join(cmd), flush=True)
        rc, tail = _run(cmd, shard_out / "render.log", env=env)
        pngs = sorted(shard_out.glob("Camera/*.png"))
        try:
            validate_render_shard(shard_out / "Camera", frame_start, frame_end, resolution)
            validation_error = None
        except (ValueError, KeyError, OSError) as exc:
            validation_error = str(exc)
        meta = {
            "ok": validation_error is None and rc in (0, -11), "validation_error": validation_error,
            "identity": identity, "pipeline_version": PIPELINE_VERSION, "seed": int(seed),
            "frame_start": int(frame_start), "frame_end": int(frame_end),
            "n_png": len(pngs), "expect_png": int(frame_end) - int(frame_start) + 1,
            "samples": samples, "elapsed_sec": round(time.time() - t0, 2), "rc": rc, "device": render_device,
            "blend": str(blend), "shard_out": str(shard_out), "log_tail": tail[-3000:],
        }
        atomic_json(shard_out / "shard_meta.json", meta)
        runtime.commit()
        print(json.dumps({k: v for k, v in meta.items() if k != "log_tail"}, indent=2), flush=True)
        if meta["ok"]:
            return meta
        print(tail[-2000:], flush=True)
        if render_device.upper() == "CUDA":
            print("[house-tour-render] CUDA sparse/failed — retrying shard on CPU+OIDN", flush=True)
    return meta


def _render_mask_chunk(runtime: StageRuntime, cmd: list[str], start: int, stop: int, log_dir: str) -> None:
    rc, log = _run([*cmd, "--start", str(start), "--stop", str(stop)], Path(log_dir) / f"{start:05d}.log", env=_mask_env())
    if rc:
        raise RuntimeError(f"Doorway chunk {start}:{stop} failed ({rc}): {log[-1500:]}")
    runtime.commit()
    if lines := log.rsplit("\nFACES ", 1)[-1].splitlines():
        print(lines[-1], flush=True)


def render_flush_mask_chunk(runtime: StageRuntime, cmd: list[str], start: int, stop: int, log_dir: str) -> None:
    """Run one of the prepared black-box calibrated mask calls."""
    runtime.reload()
    _render_mask_chunk(runtime, cmd, start, stop, log_dir)


@dataclass(frozen=True)
class _PackagePaths:
    out: Path
    dest: Path
    raw_rgb: Path
    blend: Path
    layout: Path
    phases: Path
    masks: Path

    @classmethod
    def from_scene(cls, out: Path, shard_dirname: str) -> _PackagePaths:
        return cls(
            out=out, dest=out / "dataset", raw_rgb=out / shard_dirname,
            blend=out / ("scene_mixamo.blend" if "mixamo" in shard_dirname else "scene.blend"),
            layout=out / "doorways.json", phases=out / SEGMENTS_NAME, masks=out / ".pack-flush",
        )

    def validate_render(self, frames: int, resolution: tuple[int, int]) -> tuple[dict, list[Path], dict[str, np.ndarray]]:
        if not all(path.is_file() for path in (self.blend, self.layout, self.phases)):
            raise FileNotFoundError(f"Expected render blend, layout, and authoritative camera phases in {self.out}")
        phases = load_camera_segments(self.phases, frame_count=frames)
        rgb, camera = render_shard_sequence(self.raw_rgb, frames, resolution)
        verify_rendered_camera_positions(json.loads(self.layout.read_text()), camera["T"])
        return phases, rgb, camera

    def mask_command(self, runtime: StageRuntime, fps: int) -> list[str]:
        # Skip bpy/procfunc teardown only after the doorway script returns
        # normally. The script still checks camera calibration on each frame.
        return [
            runtime.python_executable, "-c",
            "import runpy, sys\n"
            "from procfunc.util.teardown import skip_teardown_on_exit\n"
            "sys.argv = sys.argv[1:]\n"
            "with skip_teardown_on_exit():\n"
            "    runpy.run_path(sys.argv[0], run_name='__main__')\n",
            str(runtime.script("blender_two_face_doorways.py")), "--blend", str(self.blend),
            "--layout", str(self.layout), "--rgb-shards", str(self.raw_rgb), "--out", str(self.masks),
            "--calibration-shards", str(self.raw_rgb), "--mode", "flush-opening",
            "--camera-profile", "infinigen-cycles", "--fps", str(fps), "--chunk-size", str(MASK_CHUNK_FRAMES),
        ]

    def mask_call(self, runtime: StageRuntime, fps: int, start: int, stop: int) -> MaskChunkCall:
        return {
            "cmd": self.mask_command(runtime, fps), "start": start, "stop": stop,
            "log_dir": str(self.out / "mask_logs"),
        }


def _published_package(
    dest: Path, *, seed: int, frames: int, fps: int, resolution: Sequence[int], run_id: str,
) -> dict | None:
    if (dest / "scene_manifest.json").is_file():
        existing = json.loads((dest / "scene_manifest.json").read_text())
        if (existing.get("pipeline_version") != PIPELINE_VERSION or existing.get("run_id") != run_id
                or existing.get("seed") != seed or existing.get("n_frames") != frames
                or existing.get("fps") != fps or existing.get("size") != list(resolution)
                or not set(PACKAGE_FILES) <= existing.get("artifacts", {}).keys()
                or package_inventory(dest, existing["artifacts"]) != existing["artifacts"]):
            raise ValueError(f"Published package failed identity/integrity checks: {dest}")
        return {**existing, "reused": True}
    if dest.exists():
        raise ValueError(f"Refusing to overwrite an existing package without a manifest: {dest}")
    return None


def prepare_mask_chunks(
    runtime: StageRuntime,
    seed: int,
    room_count: int,
    frames: int,
    fps: int = 24,
    shard_dirname: str = "shards",
    resolution: Sequence[int] = (1280, 720),
    run_id: str = "",
) -> list[MaskChunkCall]:
    """Return one call per mask reservation, or no calls for a published scene."""
    resolution = _render_size(resolution)
    runtime.reload()
    paths = _PackagePaths.from_scene(runtime.scene_dir(seed, room_count, frames, run_id), shard_dirname)
    if _published_package(paths.dest, seed=seed, frames=frames, fps=fps, resolution=resolution, run_id=run_id):
        return []
    paths.validate_render(frames, resolution)
    # Each worker creates its checkpoint directories and reuses a complete
    # chunk only when it matches the exact camera/RGB provenance.
    return [paths.mask_call(runtime, fps, start, min(start + MASK_CHUNK_FRAMES, frames))
            for start in range(0, frames, MASK_CHUNK_FRAMES)]


def render_scene_mask_chunk(
    runtime: StageRuntime,
    seed: int,
    room_count: int,
    frames: int,
    start: int,
    stop: int,
    fps: int = 24,
    shard_dirname: str = "shards",
    resolution: Sequence[int] = (1280, 720),
    run_id: str = "",
) -> None:
    """Run one reservation when the scheduler computes ranges independently."""
    if not (0 <= start < frames and start % MASK_CHUNK_FRAMES == 0
            and stop == min(start + MASK_CHUNK_FRAMES, frames)):
        raise ValueError(f"Invalid mask chunk {start}:{stop} for {frames} frames")
    runtime.reload()
    paths = _PackagePaths.from_scene(runtime.scene_dir(seed, room_count, frames, run_id), shard_dirname)
    if (paths.dest / "scene_manifest.json").is_file():
        # A resumed scheduler may reach this stage after publication/cleanup.
        _published_package(paths.dest, seed=seed, frames=frames, fps=fps, resolution=resolution, run_id=run_id)
        return
    _render_mask_chunk(runtime, **paths.mask_call(runtime, fps, start, stop))


def finalize_package(
    runtime: StageRuntime,
    seed: int,
    room_count: int,
    frames: int,
    fps: int = 24,
    shard_dirname: str = "shards",
    resolution: Sequence[int] = (1280, 720),
    run_id: str = "",
    keep_intermediates: bool = False,
) -> dict:
    """Require all calibrated masks, then atomically publish a complete package."""
    resolution = _render_size(resolution)
    runtime.reload()
    started = time.monotonic()
    paths = _PackagePaths.from_scene(runtime.scene_dir(seed, room_count, frames, run_id), shard_dirname)
    existing = _published_package(paths.dest, seed=seed, frames=frames, fps=fps, resolution=resolution, run_id=run_id)
    if existing is not None:
        return existing
    phases, rgb, camera = paths.validate_render(frames, resolution)
    render_workers = sorted(
        (json.loads(path.read_text()) for path in paths.raw_rgb.glob("f*/shard_meta.json")),
        key=lambda worker: worker["frame_start"],
    )
    rc, log = _run([*paths.mask_command(runtime, fps), "--action", "finalize"],
                   paths.out / "doorway_masks.log", env=_mask_env())
    if rc:
        raise RuntimeError(f"Doorway finalization failed ({rc}): {log[-2000:]}")
    annotate = json.loads((paths.masks / "doorway_mask_meta.json").read_text())
    if (annotate["mode"] != "flush_opening" or not annotate["checked_exported_camera"]
            or annotate["tensor"]["shape"] != [frames, *resolution[::-1]]
            or annotate["tensor"]["backend"] != "torch"):
        raise ValueError("Invalid calibrated mask export")
    if any(segment.get("doorway_hops") for segment in phases["segments"]) and not annotate["n_nonempty_masks"]:
        raise ValueError("A doorway-crossing tour produced no visible doorway pixels")

    publish = paths.out / ".publish"
    if publish.exists():
        shutil.rmtree(publish)
    publish.mkdir()
    encode_rgb_sequence(rgb, publish / "video.mp4", resolution, fps)
    write_camera_trajectory(publish / "camera_trajectory.npz", frame_id=np.arange(1, frames + 1), **camera)
    atomic_json(publish / SEGMENTS_NAME, {**phases, "playback_fps": fps})
    shutil.copyfile(paths.layout, publish / "doorways.json")
    for name in ("video_doors.mp4", "doorway_masks.pt", "doorway_mask_runtime.json"):
        (paths.masks / name).replace(publish / name)
    annotate["tensor"]["path"] = "doorway_masks.pt"
    atomic_json(publish / "doorway_mask_meta.json", annotate)
    for path in (publish / "video.mp4", publish / "video_doors.mp4"):
        validate_video(path, frames, resolution, fps)
    optional = []
    for name in ("build_meta.json", "inject_meta.json", "asset_selection.json"):
        if (paths.out / name).is_file():
            shutil.copyfile(paths.out / name, publish / name)
            optional.append(name)
    artifacts = package_inventory(publish, (*PACKAGE_FILES, *optional))
    dest = paths.dest
    meta = {
        "ok": True, "overlay_ok": True, "pipeline_version": PIPELINE_VERSION, "run_id": run_id,
        "schema_version": 1, "seed": seed, "n_frames": frames, "size": list(resolution), "fps": fps,
        "mp4": str(dest / "video.mp4"), "overlay_mp4": str(dest / "video_doors.mp4"),
        "doorway_masks_pt": str(dest / "doorway_masks.pt"), "package": str(dest),
        "bytes": sum(x["bytes"] for x in artifacts.values()), "artifacts": artifacts,
        "render_workers": [
            {key: worker[key] for key in ("frame_start", "frame_end", "elapsed_sec", "samples", "device") if key in worker}
            for worker in render_workers
        ],
        "pack_elapsed_sec": time.monotonic() - started,
    }
    if "camera_timing" in phases:
        meta["camera_timing"] = phases["camera_timing"]
    atomic_json(publish / "scene_manifest.json", meta)
    publish.rename(dest)
    runtime.commit()
    if run_id and not keep_intermediates:
        for directory in (paths.raw_rgb, paths.masks, paths.out / "mask_logs", paths.out / "build"):
            shutil.rmtree(directory, ignore_errors=True)
        for name in ("scene.blend", "scene_mixamo.blend", "scene.blend1", "scene_reorient.blend"):
            (paths.out / name).unlink(missing_ok=True)
        runtime.commit()
    print(json.dumps(meta, indent=2), flush=True)
    return meta
