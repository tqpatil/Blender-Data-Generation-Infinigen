"""Place 1–2 Mixamo actors per room with floor + clearance + mutual spacing."""

from __future__ import annotations

import math
import random
from pathlib import Path


def _ray_down(x, y, z_start, hide_mixamo=True):
    import bpy
    from mathutils import Vector

    hidden = []
    if hide_mixamo:
        for o in bpy.data.objects:
            if "mixamo" in o.name.lower():
                hidden.append((o, o.hide_get()))
                o.hide_set(True)
        bpy.context.view_layer.update()
    try:
        dg = bpy.context.evaluated_depsgraph_get()
        ok, loc, _n, _i, _obj, _m = bpy.context.scene.ray_cast(
            dg, Vector((x, y, z_start)), Vector((0.0, 0.0, -1.0))
        )
        if ok and loc is not None:
            return float(loc.z), True
        return None, False
    finally:
        for o, was in hidden:
            o.hide_set(was)
        if hidden:
            bpy.context.view_layer.update()


def _clearance_ok(x, y, z0, radius=0.72, heights=(0.3, 0.55, 0.85, 1.15, 1.45)):
    """Reject if furniture/walls are within radius (chair→torso heights)."""
    import bpy
    from mathutils import Vector

    # Hide Mixamos so we only test scene furniture / walls
    hidden = []
    for o in bpy.data.objects:
        if "mixamo" in o.name.lower():
            hidden.append((o, o.hide_get()))
            o.hide_set(True)
    if hidden:
        bpy.context.view_layer.update()
    try:
        dg = bpy.context.evaluated_depsgraph_get()
        # Reject standing under a table/desk (hit between knees and chest), not ceilings
        ok_up, loc_up, *_ = bpy.context.scene.ray_cast(
            dg, Vector((x, y, z0 + 0.05)), Vector((0.0, 0.0, 1.0))
        )
        if ok_up and loc_up is not None:
            dz = float(loc_up.z) - (z0 + 0.05)
            if 0.25 <= dz <= 1.2:
                return False
        for h in heights:
            origin = Vector((x, y, z0 + h))
            # 45° step (was 30°) — ~1.5× fewer scene rays with same practical clearance.
            for ang in range(0, 360, 45):
                rad = math.radians(ang)
                direction = Vector((math.cos(rad), math.sin(rad), 0.0))
                ok, loc, _n, _i, _obj, _m = bpy.context.scene.ray_cast(
                    dg, origin, direction
                )
                if ok and loc is not None:
                    dist = (Vector(loc) - origin).length
                    if dist < radius:
                        return False
        return True
    finally:
        for o, was in hidden:
            o.hide_set(was)
        if hidden:
            bpy.context.view_layer.update()


def _floor_ok(z_hit, z0, tol=0.12):
    """True floor only — reject bed/sofa tops as standing surfaces."""
    return z_hit is not None and abs(float(z_hit) - float(z0)) <= tol


def _floor_hit_ok(x, y, z0):
    """Ray down must hit near room floor, not furniture named bed/sofa/table."""
    import bpy
    from mathutils import Vector

    hidden = []
    for o in bpy.data.objects:
        if "mixamo" in o.name.lower():
            hidden.append((o, o.hide_get()))
            o.hide_set(True)
    if hidden:
        bpy.context.view_layer.update()
    try:
        dg = bpy.context.evaluated_depsgraph_get()
        ok, loc, _n, _i, obj, _m = bpy.context.scene.ray_cast(
            dg, Vector((x, y, z0 + 2.4)), Vector((0.0, 0.0, -1.0))
        )
        if not ok or loc is None:
            return None
        if not _floor_ok(float(loc.z), z0):
            return None
        if obj is not None:
            low = obj.name.lower()
            bad = (
                "bed",
                "sofa",
                "couch",
                "table",
                "desk",
                "chair",
                "shelf",
                "cabinet",
                "counter",
                "toilet",
                "bathtub",
                "sink",
            )
            if any(b in low for b in bad):
                return None
        return float(loc.z)
    finally:
        for o, was in hidden:
            o.hide_set(was)
        if hidden:
            bpy.context.view_layer.update()


def sample_actor_xy(
    room,
    placed,
    rng,
    max_tries=80,
    avoid_xy=None,
    min_cam_dist: float = 2.0,
):
    """Return (x, y, z_floor) or None. Stays off furniture and away from avoid_xy."""
    x0 = float(room["mins"][0]) + 1.05
    x1 = float(room["maxs"][0]) - 1.05
    y0 = float(room["mins"][1]) + 1.05
    y1 = float(room["maxs"][1]) - 1.05
    z0 = float(room["z0"])
    if x1 <= x0 or y1 <= y0:
        return None
    avoid_xy = list(avoid_xy or [])
    for _ in range(max_tries):
        x = rng.uniform(x0, x1)
        y = rng.uniform(y0, y1)
        # Mutual spacing
        if any(math.hypot(x - px, y - py) < 1.2 for px, py, *_rest in placed):
            continue
        if any(math.hypot(x - ax, y - ay) < float(min_cam_dist) for ax, ay in avoid_xy):
            continue
        z_hit = _floor_hit_ok(x, y, z0)
        if z_hit is None:
            continue
        if not _clearance_ok(x, y, z0, radius=0.85):
            continue
        return (x, y, float(z_hit))
    return None


def _remove_actor(entry: dict) -> None:
    """Delete armature + every mesh tied to it (incl. FBX orphans)."""
    import bpy

    objs = []
    arm = entry.get("arm")
    if arm is not None:
        objs.append(arm)
    objs.extend(entry.get("meshes") or [])
    # Sweep any leftover children / same-prefix skins from FBX import
    prefixes = []
    if arm is not None and getattr(arm, "name", None):
        prefixes.append(arm.name)
        # mixamo_actor_r{i}_{k} → mixamo_skin_r{i}_{k}_*
        if arm.name.startswith("mixamo_actor_"):
            prefixes.append("mixamo_skin_" + arm.name[len("mixamo_actor_") :])
    for o in list(bpy.data.objects):
        if any(o.name.startswith(p) for p in prefixes if p):
            objs.append(o)
        elif arm is not None and o.parent == arm:
            objs.append(o)
    seen = set()
    for o in objs:
        if o is None or id(o) in seen:
            continue
        seen.add(id(o))
        try:
            if o.name in bpy.data.objects:
                bpy.data.objects.remove(o, do_unlink=True)
        except Exception:
            pass


def list_emote_clips(mixamo_dir: Path) -> list[Path]:
    """Standing Mixamo emote FBXs under ``mixamo_dir/emotes`` (if present)."""
    emote_dir = Path(mixamo_dir) / "emotes"
    if not emote_dir.is_dir():
        return []
    clips = []
    for p in sorted(emote_dir.glob("*.fbx")):
        try:
            if p.is_file() and p.stat().st_size > 10_000:
                clips.append(p)
        except OSError:
            continue
    return clips


def place_actors_in_rooms(
    rooms,
    mixamo_dir: Path,
    roster=("Remy", "Michelle", "Aj", "James", "YBot_Walking"),
    seed: int = 0,
    target_height: float = 1.72,
    max_per_room: int = 2,
    max_total: int | None = None,
    room_indices: list[int] | None = None,
    avoid_xy_by_room: dict | None = None,
    min_cam_dist: float = 2.0,
    walk_fbx: Path | str | None = None,
):
    """Import Mixamos with a hard cap of ≤2 per room (and optional global max).

    If `room_indices` is set, only those rooms get actors (avoids crowding the
    camera with off-tour rooms bleeding through doorways).

    When ``mixamo_dir/emotes`` has Mixamo standing clips, each actor gets a
    random in-place emote (idle / look-around / clap / …) instead of Walking.

    ``walk_fbx`` overrides the locomotion clip (catalog / --actor-locomotion).
    """
    import bpy

    from lbmca.synth.mixamo_actor import (
        import_mixamo_actor,
        load_mixamo_action,
        set_actor_on_path,
    )

    mixamo_dir = Path(mixamo_dir)
    if walk_fbx is not None:
        walk_fbx = Path(walk_fbx)
        if not walk_fbx.is_file():
            walk_fbx = mixamo_dir / walk_fbx.name
    else:
        walk_fbx = mixamo_dir / "Walking.fbx"
    if not walk_fbx.is_file():
        walk_fbx = mixamo_dir / "YBot_Walking.fbx"
    # Hard rule: never more than 2 Mixamos in one room
    max_per_room = max(0, min(int(max_per_room), 2))
    if max_total is not None:
        max_total = max(0, int(max_total))
    rng = random.Random(int(seed))
    available = []
    for name in roster:
        p = mixamo_dir / f"{name}.fbx"
        if p.is_file():
            available.append(name)
    if not available:
        raise RuntimeError(f"No Mixamo FBX in {mixamo_dir}")
    emote_clips = list_emote_clips(mixamo_dir)
    print(
        f"[place] emote_pool={len(emote_clips)} "
        f"({', '.join(p.stem for p in emote_clips[:8])}{'…' if len(emote_clips) > 8 else ''})",
        flush=True,
    )

    if room_indices is None:
        room_indices = list(range(len(rooms)))
    else:
        room_indices = [int(i) for i in room_indices if 0 <= int(i) < len(rooms)]
    avoid_xy_by_room = avoid_xy_by_room or {}

    placed_all = []
    used_emotes: list[str] = []
    for ri in room_indices:
        room = rooms[ri]
        if max_total is not None and len(placed_all) >= max_total:
            break
        # 0/1/2 with preference for 1–2 when space allows
        n = rng.choice((1, 1, 2))
        n = min(n, max_per_room)
        if max_total is not None:
            n = min(n, max_total - len(placed_all))
        room_placed = []
        chars = list(available)
        rng.shuffle(chars)
        avoid = list(avoid_xy_by_room.get(ri, []))
        for k in range(n):
            char = chars[k % len(chars)]
            # Prefer distinct when possible
            if n == 2 and k == 1 and len(chars) > 1:
                char = chars[1] if chars[0] == chars[k % len(chars)] else chars[1]
            sample = sample_actor_xy(
                room,
                room_placed,
                rng,
                avoid_xy=avoid,
                min_cam_dist=min_cam_dist,
            )
            if sample is None:
                print(f"[place] room{ri} actor{k} failed clearance — skip", flush=True)
                break
            x, y, zf = sample
            fbx = mixamo_dir / f"{char}.fbx"
            anim = None
            if emote_clips:
                # Prefer unused emotes so co-actors don't share the same gesture.
                unused = [c for c in emote_clips if c.stem not in used_emotes]
                pool = unused or list(emote_clips)
                anim = rng.choice(pool)
                used_emotes.append(anim.stem)
            elif char.endswith("_Walking") or char == "YBot_Walking":
                anim = fbx
            else:
                anim = mixamo_dir / "Walking.fbx"
                if not anim.is_file():
                    anim = fbx
            # Unique armature names
            arm, meshes, scale, action = import_mixamo_actor(
                fbx, anim, target_height, place_xy=(x, y), floor_z=zf
            )
            arm.name = f"mixamo_actor_r{ri}_{k}"
            for mi, m in enumerate(meshes):
                m.name = f"mixamo_skin_r{ri}_{k}_{mi}"
            walk_action = None
            walk_src = walk_fbx if walk_fbx.is_file() else None
            if char.endswith("_Walking") or char == "YBot_Walking":
                walk_src = fbx
            if walk_src is not None and Path(anim).resolve() != Path(walk_src).resolve():
                try:
                    walk_action = load_mixamo_action(walk_src, global_scale=float(scale))
                except Exception as exc:
                    print(f"[place] walk action load failed ({walk_src.name}): {exc}", flush=True)
                    walk_action = action
            else:
                walk_action = action
            yaw = rng.uniform(-math.pi, math.pi)
            set_actor_on_path(arm, meshes, (x, y), zf, yaw=yaw)
            room_placed.append((x, y, zf))
            placed_all.append(
                {
                    "arm": arm,
                    "meshes": meshes,
                    "action": action,
                    "walk_action": walk_action,
                    "room_i": ri,
                    "xy": (x, y),
                    "z": zf,
                    "character": char,
                    "anim": Path(anim).stem,
                    "yaw": yaw,
                    "scale": scale,
                }
            )
            print(
                f"[place] room{ri} {char} anim={Path(anim).stem} "
                f"walk={Path(walk_src).stem if walk_src else 'none'} "
                f"at ({x:.2f},{y:.2f},{zf:.2f}) yaw={yaw:.2f}",
                flush=True,
            )
        bpy.context.view_layer.update()

    # Final safety: drop any room that somehow exceeded the cap
    by_room: dict[int, list] = {}
    for p in placed_all:
        by_room.setdefault(int(p["room_i"]), []).append(p)
    kept = []
    for ri, group in sorted(by_room.items()):
        if len(group) > max_per_room:
            print(
                f"[place] WARN room{ri} had {len(group)} actors — keeping {max_per_room}",
                flush=True,
            )
            for extra in group[max_per_room:]:
                _remove_actor(extra)
            group = group[:max_per_room]
        kept.extend(group)
    counts = {ri: sum(1 for p in kept if int(p["room_i"]) == ri) for ri in by_room}
    print(f"[place] per_room_counts={counts} max_per_room={max_per_room}", flush=True)
    assert all(c <= max_per_room for c in counts.values()), counts
    return kept


def _wrap_pi(a: float) -> float:
    return (float(a) + math.pi) % (2.0 * math.pi) - math.pi


def _slerp_yaw(a: float, b: float, u: float) -> float:
    """Shortest-arc yaw interpolation; u in [0, 1]."""
    u = max(0.0, min(1.0, float(u)))
    d = _wrap_pi(float(b) - float(a))
    return _wrap_pi(float(a) + u * d)


def _actor_xy_at(track_or_none, frame: int, fallback_xy) -> tuple[float, float]:
    if track_or_none is None:
        return float(fallback_xy[0]), float(fallback_xy[1])
    xy = track_or_none.get("xy") or []
    if not xy:
        return float(fallback_xy[0]), float(fallback_xy[1])
    i = max(0, min(int(frame), len(xy) - 1))
    return float(xy[i][0]), float(xy[i][1])


def bake_actor_motion(
    placed: list,
    rooms: list,
    n_frames: int,
    seed: int = 0,
    walk_speed: float = 1.8,
    emote_frames: tuple = (28, 48),
    walk_frames: tuple = (12, 36),
    segment_clear=None,
    point_clear=None,
    cam_xy_by_room: dict | None = None,
    min_cam_dist: float = 2.8,
    allow_walks: bool = True,
    min_actor_dist: float = 1.15,
    min_walk_m: float = 0.85,
    max_walk_m: float = 3.2,
    fps: float = 15.0,
    brake_frames: int = 10,
    actor_radius_m: float = 0.78,
):
    """Per-frame XY/yaw tracks: emote → walk to a new spot → brake/emote → …

    Root travel uses catalog/measured Mixamo gait speed (root-motion equivalent):
    armature XY is projected along a collision-safe chord at ``walk_speed`` m/s.
    Bone location fcurves stay muted (Blender Mixamo axis quirk); hips displacement
    is encoded as this speed instead of unmuted bone locs.

    ``point_clear(x, y, z)`` optional ESDF/extra gate. ``brake_frames`` trims the
    end of a walk into emote/stop so NLA can blend before obstacles.
    """
    from lbmca.synth.mixamo_actor import face_yaw_from_tangent

    rng = random.Random(int(seed) + 99)
    min_walk = max(0.2, float(min_walk_m))
    max_walk = max(min_walk + 0.1, float(max_walk_m))
    fps = max(1.0, float(fps))
    brake_n = max(0, int(brake_frames))
    radius = max(0.55, float(actor_radius_m))
    cam_xy_by_room = cam_xy_by_room or {}
    tracks: list[dict | None] = [None] * len(placed)
    walks_attempted = 0
    walks_skipped_clearance = 0
    for pi, p in enumerate(placed):
        ri = int(p["room_i"])
        room = rooms[ri]
        x0, y0, zf = float(p["xy"][0]), float(p["xy"][1]), float(p["z"])
        yaw = float(p.get("yaw") or 0.0)
        xs = [x0]
        ys = [y0]
        yaws = [yaw]
        modes = ["emote"]
        t = 1
        cur_x, cur_y, cur_yaw = x0, y0, yaw
        avoid = list(cam_xy_by_room.get(ri, []))
        # Re-validate spawn; if on furniture, freeze in place for whole clip
        spawn_ok = _clearance_ok(cur_x, cur_y, zf, radius=radius)
        if point_clear is not None and spawn_ok:
            try:
                spawn_ok = bool(point_clear(cur_x, cur_y, zf))
            except Exception:
                pass

        def _blocked_by_actors(x: float, y: float, frame: int) -> bool:
            for oj, op in enumerate(placed):
                if oj == pi or int(op["room_i"]) != ri:
                    continue
                ox, oy = _actor_xy_at(tracks[oj], frame, op["xy"])
                if math.hypot(x - ox, y - oy) < float(min_actor_dist):
                    return True
            return False

        def _xy_clear(x: float, y: float) -> bool:
            if not _clearance_ok(x, y, zf, radius=radius):
                return False
            if point_clear is not None:
                try:
                    if not bool(point_clear(x, y, zf)):
                        return False
                except Exception:
                    return False
            return True

        while t < n_frames:
            n_e = rng.randint(emote_frames[0], emote_frames[1])
            for _ in range(n_e):
                if t >= n_frames:
                    break
                xs.append(cur_x)
                ys.append(cur_y)
                yaws.append(cur_yaw)
                modes.append("emote")
                t += 1
            if t >= n_frames or not allow_walks or not spawn_ok:
                continue

            walk_pts = None
            face = cur_yaw
            # Other actors currently in this room (static fallback for unbaked).
            others_here = [
                (float(op["xy"][0]), float(op["xy"][1]), float(op["z"]))
                for oj, op in enumerate(placed)
                if oj != pi and int(op["room_i"]) == ri
            ]
            for _try in range(12):
                walks_attempted += 1
                goal = sample_actor_xy(
                    room,
                    [(cur_x, cur_y, zf)] + others_here,
                    rng,
                    max_tries=40,
                    avoid_xy=avoid,
                    min_cam_dist=min_cam_dist,
                )
                if goal is None:
                    walks_skipped_clearance += 1
                    continue
                gx, gy, _gz = goal
                if not _xy_clear(gx, gy):
                    walks_skipped_clearance += 1
                    continue
                dist = math.hypot(gx - cur_x, gy - cur_y)
                if dist < min_walk or dist > max_walk:
                    continue
                n_w = max(
                    walk_frames[0],
                    min(
                        walk_frames[1],
                        int(dist / max(walk_speed, 1e-3) * fps),
                    ),
                )
                n_w = min(n_w, n_frames - t)
                if n_w < 4:
                    continue
                path_ok = True
                pts = []
                for k in range(1, n_w + 1):
                    u = k / n_w
                    x = cur_x + (gx - cur_x) * u
                    y = cur_y + (gy - cur_y) * u
                    frame_i = t + k - 1
                    if any(math.hypot(x - ax, y - ay) < min_cam_dist for ax, ay in avoid):
                        path_ok = False
                        break
                    if _blocked_by_actors(x, y, frame_i):
                        path_ok = False
                        break
                    if not _xy_clear(x, y):
                        path_ok = False
                        break
                    if segment_clear is not None:
                        prev = pts[-1] if pts else (cur_x, cur_y)
                        a2 = (prev[0], prev[1], zf + 0.9)
                        b = (x, y, zf + 0.9)
                        if not segment_clear(a2, b):
                            path_ok = False
                            break
                    pts.append((x, y))
                if path_ok and pts:
                    walk_pts = pts
                    face = face_yaw_from_tangent((gx - cur_x, gy - cur_y))
                    break
                walks_skipped_clearance += 1

            if walk_pts is None:
                # No clear relocation — stay put and try again after another emote.
                continue
            # Brake: last frames freeze XY and switch to emote so NLA blends out of walk.
            n_brake = min(brake_n, max(0, len(walk_pts) // 3))
            cruise = walk_pts[: max(1, len(walk_pts) - n_brake)]
            n_turn = min(6, len(cruise))
            for wi, (x, y) in enumerate(cruise):
                u = 1.0 if n_turn <= 1 else min(1.0, (wi + 1) / float(n_turn))
                yaw_i = _slerp_yaw(cur_yaw, face, u)
                xs.append(x)
                ys.append(y)
                yaws.append(yaw_i)
                modes.append("walk")
                t += 1
            hold_x, hold_y = cruise[-1]
            for _ in range(len(walk_pts) - len(cruise)):
                if t >= n_frames:
                    break
                xs.append(hold_x)
                ys.append(hold_y)
                yaws.append(face)
                modes.append("emote")
                t += 1
            cur_x, cur_y, cur_yaw = hold_x, hold_y, face
        while len(xs) < n_frames:
            xs.append(cur_x)
            ys.append(cur_y)
            yaws.append(cur_yaw)
            modes.append("emote")
        tracks[pi] = {
            "room_i": ri,
            "xy": list(zip(xs[:n_frames], ys[:n_frames])),
            "yaw": yaws[:n_frames],
            "z": zf,
            "mode": modes[:n_frames],
            "walk_speed_mps": float(walk_speed),
        }
        print(
            f"[place] motion actor{pi} room{ri} emote={modes.count('emote')} "
            f"walk={modes.count('walk')} spawn_ok={spawn_ok} walks={allow_walks} "
            f"speed={walk_speed:.2f}m/s",
            flush=True,
        )
    # Second pass: actors baked earlier couldn't see later peers' paths. Reject
    # residual overlaps by freezing the higher-index actor in place on conflicts.
    for pi in range(len(tracks)):
        tr = tracks[pi]
        if tr is None:
            continue
        ri = int(tr["room_i"])
        xy = list(tr["xy"])
        yaw = list(tr["yaw"])
        mode = list(tr["mode"])
        for ti in range(len(xy)):
            x, y = float(xy[ti][0]), float(xy[ti][1])
            conflict = False
            for oj in range(pi):
                otr = tracks[oj]
                if otr is None or int(otr["room_i"]) != ri:
                    continue
                ox, oy = _actor_xy_at(otr, ti, placed[oj]["xy"])
                if math.hypot(x - ox, y - oy) < float(min_actor_dist):
                    conflict = True
                    break
            if conflict and ti > 0:
                xy[ti] = xy[ti - 1]
                yaw[ti] = yaw[ti - 1]
                mode[ti] = "emote"
        tr["xy"] = xy
        tr["yaw"] = yaw
        tr["mode"] = mode
    print(
        f"[place] locomotion_stats walks_attempted={walks_attempted} "
        f"walks_skipped_clearance={walks_skipped_clearance} speed={walk_speed:.2f}",
        flush=True,
    )
    return [tr for tr in tracks if tr is not None]
