"""Shared Mixamo actor helpers for Blender synth scripts.

The legacy retarget transfers bone rotations only. The house-tour motion baker
measures native root travel separately and solves foot targets on the skin rig.
"""

from __future__ import annotations

import math
from pathlib import Path


def mesh_world_pts(meshes):
    import numpy as np
    import bpy
    from mathutils import Vector

    bpy.context.view_layer.update()
    pts = []
    dg = bpy.context.evaluated_depsgraph_get()
    for m in meshes:
        if m.name not in bpy.data.objects:
            continue
        try:
            ev = m.evaluated_get(dg)
            me = ev.to_mesh()
            for v in me.vertices:
                pts.append(ev.matrix_world @ v.co)
            ev.to_mesh_clear()
        except Exception:
            for c in m.bound_box:
                pts.append(m.matrix_world @ Vector(c))
    if not pts:
        return None
    return np.array([[p.x, p.y, p.z] for p in pts], dtype=np.float64)


def _clear_lb_nla_tracks(arm) -> None:
    if arm.animation_data is None:
        arm.animation_data_create()
    anim = arm.animation_data
    anim.action = None
    for track in list(anim.nla_tracks):
        if track.name.startswith("LB_TrajectoryTiming"):
            try:
                anim.nla_tracks.remove(track)
            except Exception:
                pass


def _action_span(action, max_action_span: int) -> tuple[float, float, float]:
    f0 = float(action.frame_range[0])
    f1 = min(float(action.frame_range[1]), f0 + max(1, int(max_action_span)))
    return f0, f1, max(1.0, f1 - f0)


def _configure_strip_blend(strip, blend: float = 8.0) -> None:
    """Crossfade at strip edges so REPLACE seams don't snap bones."""
    b = max(0.0, float(blend))
    try:
        # A blend-in on the first strip fades from Blender's rest pose (T-pose).
        # Start at full influence; only later strip boundaries may crossfade.
        strip.blend_in = 0.0 if float(strip.frame_start) <= 0.001 else b
        strip.blend_out = b
    except Exception:
        pass
    try:
        # Respect the explicit zero blend-in at frame zero.
        strip.use_auto_blend = False
    except Exception:
        pass


def _add_looped_strip(
    track,
    action,
    name: str,
    start: float,
    end: float,
    f0: float,
    f1: float,
    span: float,
    *,
    allow_repeat: bool = True,
    blend: float = 8.0,
):
    """Place one or more NLA strips covering [start, end] at native 1:1 timing.

    When ``allow_repeat`` is False (non-cyclic clip), play once then HOLD_FORWARD
    instead of repeating (avoids arm teleports at loop boundaries).
    """
    duration = max(float(end) - float(start), 1.0)
    strip = track.strips.new(name, int(start), action)
    strip.action_frame_start = f0
    strip.action_frame_end = f1
    strip.scale = 1.0
    strip.blend_type = "REPLACE"
    strip.influence = 1.0
    strip.frame_start = float(start)
    # HOLD_FORWARD (not NOTHING): NOTHING left rest-pose / origin flashes in the
    # 1-frame seams between emote↔walk REPLACE strips (actors "vanishing").
    if duration > span + 0.5 and allow_repeat:
        try:
            strip.repeat = duration / span
            strip.frame_end = float(end)
            strip.extrapolation = "HOLD_FORWARD"
            _configure_strip_blend(strip, blend)
            return [strip]
        except Exception:
            pass
        strip.frame_end = min(float(start) + span, float(end))
        strip.extrapolation = "HOLD_FORWARD"
        _configure_strip_blend(strip, blend)
        strips = [strip]
        t = float(start) + span
        i = 1
        while t < float(end) - 0.5:
            more = track.strips.new(f"{name}_{i}", int(t), action)
            more.action_frame_start = f0
            more.action_frame_end = f1
            more.scale = 1.0
            more.blend_type = "REPLACE"
            more.influence = 1.0
            more.frame_start = t
            more.frame_end = min(t + span, float(end))
            more.extrapolation = "HOLD_FORWARD"
            _configure_strip_blend(more, blend)
            strips.append(more)
            t += span
            i += 1
        return strips
    # Non-cyclic / short: one playthrough, hold last pose for the rest.
    strip.frame_end = float(end)
    strip.extrapolation = "HOLD_FORWARD"
    _configure_strip_blend(strip, blend)
    return [strip]


def _enable_nla(arm) -> None:
    """Ensure NLA strips evaluate (action slot cleared, use_nla on)."""
    anim = arm.animation_data
    if anim is None:
        anim = arm.animation_data_create()
    anim.action = None
    # Blender 3.x/4.x: without use_nla, tracks are ignored when tweaking.
    if hasattr(anim, "use_nla"):
        anim.use_nla = True


def action_loops_cleanly(
    arm,
    action,
    *,
    max_action_span: int = 90,
    max_euler_delta: float = 0.55,
) -> bool:
    """True if start/end bone rotations are close enough to loop without a snap."""
    import bpy
    import mathutils

    if action is None or arm is None:
        return False
    anim = arm.animation_data_create()
    prev_action = anim.action
    prev_use_nla = getattr(anim, "use_nla", True)
    prev_frame = int(bpy.context.scene.frame_current)
    if hasattr(anim, "use_nla"):
        anim.use_nla = False
    anim.action = action
    f0, f1, _span = _action_span(action, max_action_span)
    bone_names = [
        n
        for n in (
            "mixamorig:Hips",
            "mixamorig:Spine",
            "mixamorig:Spine1",
            "mixamorig:Spine2",
            "mixamorig:LeftArm",
            "mixamorig:RightArm",
            "mixamorig:LeftForeArm",
            "mixamorig:RightForeArm",
            "mixamorig:LeftHand",
            "mixamorig:RightHand",
            "mixamorig:Neck",
            "mixamorig:Head",
        )
        if n in arm.pose.bones
    ]
    if len(bone_names) < 4:
        bone_names = [pb.name for pb in list(arm.pose.bones)[:16]]

    def _pose_eulers():
        out = []
        for name in bone_names:
            pb = arm.pose.bones.get(name)
            if pb is None:
                continue
            # Prefer quaternion path for Mixamo.
            try:
                q = pb.matrix.to_quaternion()
                out.append(q)
            except Exception:
                e = pb.rotation_euler
                out.append(mathutils.Euler((e[0], e[1], e[2])).to_quaternion())
        return out

    try:
        bpy.context.scene.frame_set(int(round(f0)))
        bpy.context.view_layer.update()
        q0 = _pose_eulers()
        bpy.context.scene.frame_set(int(round(f1)))
        bpy.context.view_layer.update()
        q1 = _pose_eulers()
    finally:
        anim.action = prev_action
        if hasattr(anim, "use_nla"):
            anim.use_nla = prev_use_nla
        bpy.context.scene.frame_set(prev_frame)
        bpy.context.view_layer.update()

    if not q0 or len(q0) != len(q1):
        return False
    worst = 0.0
    for a, b in zip(q0, q1):
        # Quaternion angle between start and end.
        try:
            ang = float(a.rotation_difference(b).angle)
        except Exception:
            continue
        worst = max(worst, ang)
    return worst <= float(max_euler_delta)


def configure_actor_nla_timing(
    arm,
    action,
    n_frames: int,
    max_action_span: int = 180,
    loop: bool = True,
    allow_repeat: bool | None = None,
    frame_start: int = 0,
):
    """Map an actor action onto the shared output clock via NLA.

    Blender has one global scene frame, so each actor needs its own strip.
    Default behavior plays the clip at native speed and loops it across the
    tour — stretching a short clap/wave over hundreds of frames looked like
    slow-mo walking-in-place.
    """
    import bpy

    n_frames = max(2, int(n_frames))
    _clear_lb_nla_tracks(arm)
    _enable_nla(arm)
    track = arm.animation_data.nla_tracks.new()
    track.name = "LB_TrajectoryTiming"
    track.mute = False
    f0, f1, span = _action_span(action, max_action_span)
    if allow_repeat is None:
        allow_repeat = bool(loop) and action_loops_cleanly(
            arm, action, max_action_span=max_action_span
        )
    if loop:
        strips = _add_looped_strip(
            track,
            action,
            f"LB_{action.name}",
            float(frame_start),
            float(frame_start + n_frames - 1),
            f0,
            f1,
            span,
            allow_repeat=bool(allow_repeat),
            blend=8.0,
        )
        strips[0].blend_in = 0.0
    else:
        strip = track.strips.new(f"LB_{action.name}", frame_start, action)
        strip.action_frame_start = f0
        strip.action_frame_end = f1
        strip.scale = 1.0
        strip.blend_type = "REPLACE"
        strip.influence = 1.0
        strip.frame_start = float(frame_start)
        strip.frame_end = float(frame_start + n_frames - 1)
        strip.extrapolation = "HOLD_FORWARD"
        _configure_strip_blend(strip, 8.0)
        strip.blend_in = 0.0
    _enable_nla(arm)
    bpy.context.view_layer.update()
    return {
        "action": action.name,
        "action_frame_start": f0,
        "action_frame_end": f1,
        "output_frame_start": frame_start,
        "output_frame_end": frame_start + n_frames - 1,
        "loop": bool(loop),
        "allow_repeat": bool(allow_repeat),
        "native_span": span,
        "use_nla": True,
    }


def configure_walker_nla(
    arm,
    walk_action,
    *,
    n_frames: int,
    n_move_frames: int,
    max_action_span: int = 180,
):
    """Single walk clip: loop while root XY moves, then HOLD_FORWARD (no in-place gait).

    Never blends in a separate emote action — walkers are walk-only.
    """
    import bpy

    if walk_action is None:
        raise ValueError("walk_action is required for walker NLA")
    n_frames = max(2, int(n_frames))
    n_move = max(0, min(int(n_move_frames), n_frames))
    _clear_lb_nla_tracks(arm)
    _enable_nla(arm)
    track = arm.animation_data.nla_tracks.new()
    track.name = "LB_WalkerTiming"
    track.mute = False
    f0, f1, span = _action_span(walk_action, max_action_span)
    walk_loops = action_loops_cleanly(arm, walk_action, max_action_span=max_action_span)
    segments = []
    if n_move > 0:
        _add_looped_strip(
            track,
            walk_action,
            f"LB_walk_move",
            0.0,
            float(max(n_move - 1, 0)),
            f0,
            f1,
            span,
            allow_repeat=bool(walk_loops),
            blend=6.0,
        )
        segments.append(
            {
                "mode": "walk",
                "start": 0,
                "end": n_move - 1,
                "action": walk_action.name,
                "loops": bool(walk_loops),
            }
        )
    if n_move < n_frames:
        # Frozen pose at end of travel — do not loop the gait on fixed XY.
        strip = track.strips.new(f"LB_walk_hold", max(n_move, 0), walk_action)
        strip.action_frame_start = f1
        strip.action_frame_end = f1
        strip.scale = 1.0
        strip.blend_type = "REPLACE"
        strip.influence = 1.0
        strip.frame_start = float(n_move)
        strip.frame_end = float(n_frames - 1)
        strip.extrapolation = "HOLD_FORWARD"
        _configure_strip_blend(strip, 4.0)
        segments.append(
            {
                "mode": "hold",
                "start": n_move,
                "end": n_frames - 1,
                "action": walk_action.name,
                "loops": False,
            }
        )
    _enable_nla(arm)
    bpy.context.view_layer.update()
    return {
        "segments": segments,
        "n_frames": n_frames,
        "n_move_frames": n_move,
        "use_nla": True,
        "walk_action": walk_action.name,
        "walk_loops": bool(walk_loops),
        "role": "walker",
    }


def configure_actor_mode_nla(
    arm,
    *,
    emote_action,
    walk_action,
    modes: list[str],
    max_action_span: int = 180,
    walk_speed_mps: float | None = None,
    walk_clip_speed_mps: float | None = None,
):
    """NLA strips that follow emote/walk mode segments on the shared clock.

    ``walk_speed_mps`` / ``walk_clip_speed_mps`` optionally scale walk strip
    playback so foot cadence matches projected root travel (reduces skating).
    """
    import bpy

    if walk_action is None:
        raise ValueError("walk_action is required for mode NLA (got None)")
    if (
        any(str(m).lower() == "walk" for m in modes)
        and walk_action is emote_action
        and getattr(walk_action, "name", "") == getattr(emote_action, "name", "")
    ):
        # Same Action object usually means place_mixamos fell back to the emote
        # clip for walking — that reads as sliding. Allow only if caller reused
        # a dedicated locomotion action intentionally (distinct name prefix).
        print(
            "[mixamo] WARN walk_action is the same object as emote_action; "
            "walk segments may look like sliding",
            flush=True,
        )

    n_frames = max(2, len(modes))
    _clear_lb_nla_tracks(arm)
    _enable_nla(arm)
    track = arm.animation_data.nla_tracks.new()
    track.name = "LB_TrajectoryTiming"
    track.mute = False
    emote_span = _action_span(emote_action, max_action_span)
    walk_span = _action_span(walk_action, max_action_span)
    walk_scale = 1.0
    if (
        walk_speed_mps is not None
        and walk_clip_speed_mps is not None
        and float(walk_clip_speed_mps) > 0.05
        and float(walk_speed_mps) > 0.05
    ):
        # scale>1 plays faster (shorter strides visually match higher root speed)
        ratio = float(walk_speed_mps) / float(walk_clip_speed_mps)
        walk_scale = max(0.65, min(1.6, ratio))

    blend = 8.0
    emote_loops = action_loops_cleanly(arm, emote_action, max_action_span=max_action_span)
    walk_loops = action_loops_cleanly(arm, walk_action, max_action_span=max_action_span)
    # Separate tracks so emote/walk strips can soft-blend at boundaries without
    # fighting for the same NLA track slot (same-track strips cannot overlap).
    track_emote = track
    track_walk = arm.animation_data.nla_tracks.new()
    track_walk.name = "LB_TrajectoryTiming_Walk"
    track_walk.mute = False
    segments = []
    index = 0
    while index < n_frames:
        mode = "walk" if str(modes[index]).lower() == "walk" else "emote"
        end = index + 1
        while end < n_frames:
            nxt = "walk" if str(modes[end]).lower() == "walk" else "emote"
            if nxt != mode:
                break
            end += 1
        action = walk_action if mode == "walk" else emote_action
        f0, f1, span = walk_span if mode == "walk" else emote_span
        strip_start = float(index)
        strip_end = float(max(end - 1, index))
        # Extend slightly into the neighboring mode for crossfade (other track).
        if index > 0:
            strip_start = max(0.0, strip_start - blend)
        if end < n_frames:
            strip_end = min(float(n_frames - 1), strip_end + blend)
        allow_rep = walk_loops if mode == "walk" else emote_loops
        # Short emote holds: never hard-repeat a non-cyclic gesture.
        if mode == "emote" and not emote_loops:
            allow_rep = False
        dest = track_walk if mode == "walk" else track_emote
        strips = _add_looped_strip(
            dest,
            action,
            f"LB_{mode}_{index}",
            strip_start,
            strip_end,
            f0,
            f1,
            span,
            allow_repeat=bool(allow_rep),
            blend=blend,
        )
        if mode == "walk" and abs(walk_scale - 1.0) > 1e-3:
            for strip in strips:
                try:
                    strip.scale = float(walk_scale)
                except Exception:
                    pass
        segments.append(
            {
                "mode": mode,
                "start": index,
                "end": end - 1,
                "action": action.name,
                "scale": float(walk_scale if mode == "walk" else 1.0),
                "loops": bool(allow_rep),
            }
        )
        index = end
    _enable_nla(arm)
    bpy.context.view_layer.update()
    return {
        "segments": segments,
        "n_frames": n_frames,
        "use_nla": True,
        "walk_action": walk_action.name,
        "emote_action": emote_action.name,
        "walk_scale": float(walk_scale),
        "emote_loops": bool(emote_loops),
        "walk_loops": bool(walk_loops),
        "blend_frames": float(blend),
    }


def import_fbx_on_scene_clock(**kwargs):
    """Prevent Blender's FBX importer from replacing the house-tour render FPS."""
    import bpy

    render = bpy.context.scene.render
    requested_fps, requested_base = render.fps, render.fps_base
    before = set(bpy.data.actions)
    try:
        bpy.ops.import_scene.fbx(**kwargs)
        # Blender 4.2's FBX importer converts FBX timestamps with integer
        # scene.render.fps, then leaves both scene FPS fields changed.
        scale = (requested_fps / requested_base) / render.fps
        if abs(scale - 1.0) > 1e-6:
            for action in set(bpy.data.actions) - before:
                origin = float(action.frame_range[0])
                for fc in action.fcurves:
                    for key in fc.keyframe_points:
                        x, left, right = key.co.x, key.handle_left.x, key.handle_right.x
                        key.co.x = origin + (x - origin) * scale
                        key.handle_left.x = origin + (left - origin) * scale
                        key.handle_right.x = origin + (right - origin) * scale
                    fc.update()
                if action.use_frame_range:
                    action.frame_end = origin + (action.frame_end - origin) * scale
    finally:
        render.fps, render.fps_base = requested_fps, requested_base


def load_mixamo_action(anim: Path, global_scale: float = 1.0):
    """Import a Mixamo FBX solely for its action; discard temporary objects."""
    import bpy

    anim = Path(anim)
    before = set(bpy.data.objects)
    before_actions = set(bpy.data.actions)
    import_fbx_on_scene_clock(
        filepath=str(anim),
        use_anim=True,
        ignore_leaf_bones=True,
        automatic_bone_orientation=False,
        global_scale=float(global_scale),
    )
    anim_objs = [o for o in bpy.data.objects if o not in before]
    action = None
    anim_arms = [o for o in anim_objs if o.type == "ARMATURE"]
    if anim_arms and anim_arms[0].animation_data and anim_arms[0].animation_data.action:
        action = anim_arms[0].animation_data.action
    if action is None:
        for a in bpy.data.actions:
            if a not in before_actions:
                action = a
                break
    if action is None:
        _delete_objects(anim_objs)
        raise RuntimeError(f"No action in {anim}")
    # Own copy so mute / reuse across actors stays isolated.
    owned = action.copy()
    owned.name = f"LB_{anim.stem}_{owned.name}"[:60]
    mute_non_rotation(owned)
    _delete_objects(anim_objs)
    # Drop the temporary imported action if unused.
    if action.name in bpy.data.actions and action.users == 0:
        try:
            bpy.data.actions.remove(action)
        except Exception:
            pass
    return owned


def actor_frame_state(
    actor_id: str,
    arm,
    meshes,
    frame: int,
    fps: float,
    *,
    room_i: int,
    xy,
    z: float,
    yaw: float,
    mode: str,
    padding_m: float = 0.08,
):
    """Return a conservative evaluated collider/state for one actor frame."""
    import numpy as np

    arr = mesh_world_pts(meshes)
    if arr is None or len(arr) == 0:
        center = np.array([float(xy[0]), float(xy[1]), float(z) + 0.9])
        lo = center - np.array([0.35, 0.35, 0.9])
        hi = center + np.array([0.35, 0.35, 0.9])
    else:
        lo = arr.min(axis=0) - float(padding_m)
        hi = arr.max(axis=0) + float(padding_m)
        center = 0.5 * (lo + hi)
    radius = max(
        0.28,
        0.5 * float(np.linalg.norm((hi - lo)[:2])),
    )
    return {
        "actor_id": str(actor_id),
        "frame": int(frame),
        "time_s": float(frame) / max(float(fps), 1e-6),
        "room_i": int(room_i),
        "xy": [float(xy[0]), float(xy[1])],
        "z": float(z),
        "yaw": float(yaw),
        "mode": str(mode),
        "center": center.tolist(),
        "radius_m": radius,
        "z_min": float(lo[2]),
        "z_max": float(hi[2]),
        "aabb_min": lo.tolist(),
        "aabb_max": hi.tolist(),
        "armature_matrix_world": [
            [float(v) for v in row] for row in arm.matrix_world
        ],
    }


def action_footprint_clear(
    arm,
    meshes,
    action,
    xy,
    floor_z: float,
    yaw: float,
    *,
    clearance_fn,
    n_samples: int = 8,
    max_action_span: int = 90,
    radius_scale: float = 0.55,
    min_radius: float = 0.55,
) -> bool:
    """Scrub ``action`` at a fixed root pose; require clearance on animated AABBs.

    ``clearance_fn(x, y, z, radius=...)`` should match ``place_mixamos._clearance_ok``.
    Restores prior action / NLA flags on exit.
    """
    import bpy

    if action is None or clearance_fn is None:
        return False
    anim = arm.animation_data_create()
    prev_action = anim.action
    prev_use_nla = getattr(anim, "use_nla", True)
    prev_frame = int(bpy.context.scene.frame_current)
    prev_matrix = arm.matrix_world.copy()
    if hasattr(anim, "use_nla"):
        anim.use_nla = False
    anim.action = action
    f0, f1, span = _action_span(action, max_action_span)
    n_samples = max(2, int(n_samples))
    ok = True
    try:
        for i in range(n_samples):
            u = i / max(1, n_samples - 1)
            fr = f0 + u * span
            bpy.context.scene.frame_set(int(round(fr)))
            set_actor_on_path(arm, meshes, xy, float(floor_z), yaw=float(yaw))
            bpy.context.view_layer.update()
            st = actor_frame_state(
                "tmp",
                arm,
                meshes,
                int(round(fr)),
                24.0,
                room_i=0,
                xy=xy,
                z=float(floor_z),
                yaw=float(yaw),
                mode="emote",
                padding_m=0.06,
            )
            r = max(float(min_radius), float(st["radius_m"]) * float(radius_scale))
            cx, cy = float(st["center"][0]), float(st["center"][1])
            if not clearance_fn(cx, cy, float(floor_z), radius=r):
                ok = False
                break
            lo, hi = st["aabb_min"], st["aabb_max"]
            for px, py in (
                (lo[0], lo[1]),
                (lo[0], hi[1]),
                (hi[0], lo[1]),
                (hi[0], hi[1]),
            ):
                if not clearance_fn(
                    float(px), float(py), float(floor_z), radius=max(0.35, r * 0.45)
                ):
                    ok = False
                    break
            if not ok:
                break
    finally:
        anim.action = prev_action
        if hasattr(anim, "use_nla"):
            anim.use_nla = prev_use_nla
        arm.matrix_world = prev_matrix
        bpy.context.scene.frame_set(prev_frame)
        bpy.context.view_layer.update()
    return ok


def create_actor_root(arm, name: str, xy, yaw: float):
    """Parent an armature under a stable root-motion Empty, preserving world pose."""
    import bpy

    world = arm.matrix_world.copy()
    root = bpy.data.objects.new(str(name), None)
    bpy.context.scene.collection.objects.link(root)
    root.empty_display_type = "PLAIN_AXES"
    root.empty_display_size = 0.35
    root.location = (float(xy[0]), float(xy[1]), 0.0)
    root.rotation_mode = "XYZ"
    root.rotation_euler = (0.0, 0.0, float(yaw))
    bpy.context.view_layer.update()
    arm.parent = root
    arm.matrix_world = world
    bpy.context.view_layer.update()
    return root


def ground_final_nla(
    arm,
    meshes,
    floor_z: float,
    *,
    n_frames: int,
    sample_count: int = 18,
    eps: float = 0.03,
    frame_start: int = 0,
):
    """Ground the final evaluated NLA once, then validate its whole vertical range.

    Unlike ``seat_feet`` this does not re-seat every sampled pose. A single fixed
    armature-local Z is selected from the worst (lowest) evaluated pose.
    """
    import bpy

    scene = bpy.context.scene
    prev_frame = int(scene.frame_current)
    n_frames = max(2, int(n_frames))
    count = max(4, min(int(sample_count), n_frames))
    frames = sorted(
        {
            frame_start + int(round(i * (n_frames - 1) / max(1, count - 1)))
            for i in range(count)
        }
    )
    pre_zmins = []
    try:
        for frame in frames:
            scene.frame_set(frame)
            bpy.context.view_layer.update()
            arr = mesh_world_pts(meshes)
            if arr is not None:
                pre_zmins.append(float(arr[:, 2].min()))
        if not pre_zmins:
            return {"ok": False, "error": "no_evaluated_mesh"}
        corrections = [float(floor_z) + float(eps) - z for z in pre_zmins]
        correction = max(corrections)
        arm.location.z += correction
        bpy.context.view_layer.update()

        mesh_mins = []
        mesh_maxs = []
        hips_mins = []
        hips = find_hips(arm)
        for frame in frames:
            scene.frame_set(frame)
            bpy.context.view_layer.update()
            arr = mesh_world_pts(meshes)
            if arr is None:
                continue
            mesh_mins.append(float(arr[:, 2].min()))
            mesh_maxs.append(float(arr[:, 2].max()))
            if hips is not None:
                hips_mins.append(float((arm.matrix_world @ hips.head).z))
        if not mesh_mins:
            return {"ok": False, "error": "no_post_ground_mesh"}
        height_min = min(b - a for a, b in zip(mesh_mins, mesh_maxs))
        hips_min = min(hips_mins) if hips_mins else float(floor_z) + 0.8
        correction_range = max(corrections) - min(corrections)
        ok = (
            min(mesh_mins) >= float(floor_z) - 0.02
            and hips_min >= float(floor_z) + 0.62
            and height_min >= 1.0
            and abs(correction) <= 0.28
            and correction_range <= 0.22
        )
        return {
            "ok": bool(ok),
            "mesh_min_z": min(mesh_mins),
            "mesh_max_z": max(mesh_maxs),
            "hips_min_z": hips_min,
            "height_min": height_min,
            "ground_correction": correction,
            "ground_correction_range": correction_range,
            "sample_frames": frames,
        }
    finally:
        scene.frame_set(prev_frame)
        bpy.context.view_layer.update()


def final_nla_envelope(
    arm,
    meshes,
    root,
    *,
    n_frames: int,
    sample_count: int = 24,
    padding: float = 0.12,
    frame_start: int = 0,
):
    """Conservative horizontal radius of the final evaluated actor about root."""
    import bpy
    import numpy as np

    scene = bpy.context.scene
    prev_frame = int(scene.frame_current)
    n_frames = max(2, int(n_frames))
    count = max(6, min(int(sample_count), n_frames))
    frames = sorted(
        {
            frame_start + int(round(i * (n_frames - 1) / max(1, count - 1)))
            for i in range(count)
        }
    )
    radius = 0.0
    try:
        for frame in frames:
            scene.frame_set(frame)
            bpy.context.view_layer.update()
            arr = mesh_world_pts(meshes)
            if arr is None:
                continue
            center = np.array([float(root.location.x), float(root.location.y)])
            radius = max(
                radius,
                float(np.linalg.norm(arr[:, :2] - center[None, :], axis=1).max()),
            )
        return max(0.55, float(radius) + float(padding))
    finally:
        scene.frame_set(prev_frame)
        bpy.context.view_layer.update()


def action_envelope_radius(
    arm,
    meshes,
    action,
    root_xy,
    *,
    max_action_span: int = 180,
    sample_count: int = 20,
    padding: float = 0.14,
):
    """Conservative XY radius for an action around a stable root coordinate."""
    import bpy
    import numpy as np

    scene = bpy.context.scene
    anim = arm.animation_data_create()
    prev_frame = int(scene.frame_current)
    prev_action = anim.action
    prev_use_nla = getattr(anim, "use_nla", True)
    prev_matrix = arm.matrix_world.copy()
    f0, f1, span = _action_span(action, max_action_span)
    if hasattr(anim, "use_nla"):
        anim.use_nla = False
    anim.action = action
    radius = 0.0
    try:
        for i in range(max(6, int(sample_count))):
            u = i / max(1, int(sample_count) - 1)
            scene.frame_set(int(round(f0 + u * span)))
            bpy.context.view_layer.update()
            arr = mesh_world_pts(meshes)
            if arr is None:
                continue
            center = np.asarray([float(root_xy[0]), float(root_xy[1])])
            radius = max(
                radius,
                float(np.linalg.norm(arr[:, :2] - center[None, :], axis=1).max()),
            )
        return max(0.58, radius + float(padding))
    finally:
        anim.action = prev_action
        if hasattr(anim, "use_nla"):
            anim.use_nla = prev_use_nla
        arm.matrix_world = prev_matrix
        scene.frame_set(prev_frame)
        bpy.context.view_layer.update()


def find_hips(arm):
    for n in ("mixamorig:Hips", "mixamorig_Hips", "mixamo:Hips", "Hips", "hips"):
        if n in arm.pose.bones:
            return arm.pose.bones[n]
    for pb in arm.pose.bones:
        if "hips" in pb.name.lower():
            return pb
    return None


def ensure_materials(meshes):
    import bpy

    for m in meshes:
        m.hide_render = False
        m.hide_viewport = False
        for mod in m.modifiers:
            mod.show_render = True
        if m.data.materials:
            continue
        mat = bpy.data.materials.new(name=f"LB_{m.name}")
        mat.use_nodes = True
        nt = mat.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        bsdf.inputs["Base Color"].default_value = (0.55, 0.42, 0.32, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.45
        nt.links.new(bsdf.outputs[0], out.inputs["Surface"])
        m.data.materials.append(mat)


def mute_non_rotation(action):
    """Keep Mixamo rotations only.

    Bone *location* channels disagree with Blender's Mixamo bone axes after FBX
    import (Remy/Michelle arms stretch into noodles). Standard Mixamo→Blender
    retarget uses rotations; we drive root XY ourselves and seat feet on Z.
    """
    muted = 0
    kept = 0
    for fc in list(action.fcurves):
        dp = fc.data_path or ""
        keep = "pose.bones" in dp and (
            ".rotation_quaternion" in dp
            or ".rotation_euler" in dp
            or ".rotation_axis_angle" in dp
        )
        if keep:
            kept += 1
            continue
        fc.mute = True
        muted += 1
    return muted, kept


def _raycast_floor_z(arm, fallback_z: float) -> float:
    """Hit the room floor under the actor — never furniture tops.

    Disable Mixamo in the view layer so the ray doesn't hit the actor's own mesh.
    If no clean floor hit is found, return ``fallback_z`` unchanged.
    """
    import bpy
    from mathutils import Vector

    from lbmca.synth.place_mixamos import is_furniture_name

    hidden = []
    for o in bpy.data.objects:
        if o.name.startswith("mixamo") or "mixamo" in o.name.lower():
            hidden.append((o, o.hide_get()))
            o.hide_set(True)
    bpy.context.view_layer.update()
    try:
        dg = bpy.context.evaluated_depsgraph_get()
        hips = find_hips(arm)
        if hips is not None:
            origin = arm.matrix_world @ hips.head
        else:
            origin = arm.matrix_world.translation + Vector((0.0, 0.0, 1.2))
        # Prefer the hit closest to the room floor — not furniture tops.
        best = float(fallback_z)
        best_d = 1e9
        found = False
        z_lo = float(fallback_z) - 0.12
        z_hi = float(fallback_z) + 0.12
        for dx, dy in (
            (0.0, 0.0),
            (0.2, 0.0),
            (-0.2, 0.0),
            (0.0, 0.2),
            (0.0, -0.2),
            (0.15, 0.15),
            (-0.15, -0.15),
        ):
            o = Vector((float(origin.x) + dx, float(origin.y) + dy, float(origin.z) + 1.2))
            ok, loc, _n, _i, obj, _m = bpy.context.scene.ray_cast(
                dg, o, Vector((0.0, 0.0, -1.0))
            )
            if not ok or loc is None:
                continue
            if obj is not None and is_furniture_name(obj.name):
                continue
            z = float(loc.z)
            if z_lo <= z <= z_hi:
                d = abs(z - float(fallback_z))
                if d < best_d:
                    best_d = d
                    best = z
                    found = True
        return best if found else float(fallback_z)
    finally:
        for o, was in hidden:
            o.hide_set(was)
        bpy.context.view_layer.update()


def _foot_z_min(arm, meshes) -> float | None:
    """Lowest foot bone or skinned vert Z."""
    import bpy

    zs = []
    for name in (
        "mixamorig:LeftFoot",
        "mixamorig:RightFoot",
        "mixamorig:LeftToeBase",
        "mixamorig:RightToeBase",
        "mixamorig:LeftToe_End",
        "mixamorig:RightToe_End",
    ):
        if name in arm.pose.bones:
            p = arm.matrix_world @ arm.pose.bones[name].head
            zs.append(float(p.z))
    arr = mesh_world_pts(meshes)
    if arr is not None:
        zs.append(float(arr[:, 2].min()))
    return min(zs) if zs else None


def seat_feet(arm, meshes, floor_z: float, eps: float = 0.03, *, pin_z: bool = True):
    """Lift/drop armature so feet sit on the floor under the actor.

    When ``pin_z`` is True (default), never climb onto furniture: the raycast
    target is clamped to ``floor_z ± 0.05``.
    """
    import bpy

    # Tiny bias so soles clear z-fighting without floating.
    raw = _raycast_floor_z(arm, floor_z) + 0.02
    if pin_z:
        lo = float(floor_z) - 0.05
        hi = float(floor_z) + 0.05
        target = max(lo, min(hi, float(raw)))
    else:
        target = float(raw)
    zmin = _foot_z_min(arm, meshes)
    if zmin is None:
        return 0.0
    dz = float(target) + float(eps) - float(zmin)
    arm.location.z += dz
    bpy.context.view_layer.update()
    zmin2 = _foot_z_min(arm, meshes)
    if zmin2 is not None:
        dz2 = float(target) + float(eps) - float(zmin2)
        if abs(dz2) > 1e-4:
            arm.location.z += dz2
            bpy.context.view_layer.update()
    # Hard pin: keep armature Z from drifting onto seats.
    if pin_z:
        zmin3 = _foot_z_min(arm, meshes)
        if zmin3 is not None and zmin3 > float(floor_z) + 0.12:
            arm.location.z += float(floor_z) + float(eps) - float(zmin3)
            bpy.context.view_layer.update()
    return dz

def _delete_objects(objs):
    import bpy

    for o in list(objs):
        if o.name in bpy.data.objects:
            bpy.data.objects.remove(o, do_unlink=True)


def import_mixamo_actor(
    character: Path,
    anim: Path,
    target_height: float = 1.72,
    *,
    place_xy=None,
    floor_z: float = 0.0,
):
    """Import skinned Mixamo + Walking action. Returns (arm, meshes, scale, action).

    If character == anim (baked ybot clip), imports once with use_anim=True so the
    walk is already bound — no retarget, no arm stretch.
    """
    import bpy
    import numpy as np

    character = Path(character)
    anim = Path(anim)
    baked = character.resolve() == anim.resolve()

    # Pass 1: measure rest height at global_scale=1
    before = set(bpy.data.objects)
    fbx_kwargs = dict(
        use_anim=False,
        ignore_leaf_bones=True,
        automatic_bone_orientation=False,
        global_scale=1.0,
    )
    import_fbx_on_scene_clock(filepath=str(character), **fbx_kwargs)
    probe = [o for o in bpy.data.objects if o not in before]
    probe_meshes = [o for o in probe if o.type == "MESH"]
    arr = mesh_world_pts(probe_meshes)
    if arr is None:
        _delete_objects(probe)
        raise RuntimeError(f"No mesh in {character}")
    h = float(arr[:, 2].max() - arr[:, 2].min())
    if h < 0.4:
        # Y-up residual
        h = float(arr[:, 1].max() - arr[:, 1].min())
    scale = float(target_height) / max(h, 1e-6)
    _delete_objects(probe)
    bpy.context.view_layer.update()

    # Pass 2: import character already scaled via FBX global_scale (preserves bind).
    before = set(bpy.data.objects)
    fbx_kwargs["global_scale"] = scale
    import_fbx_on_scene_clock(filepath=str(character), **fbx_kwargs)
    new_objs = [o for o in bpy.data.objects if o not in before]
    armatures = [o for o in new_objs if o.type == "ARMATURE"]
    meshes = [o for o in new_objs if o.type == "MESH"]
    if not armatures:
        raise RuntimeError(f"No armature in {character}")
    arm = armatures[0]
    arm.name = "mixamo_actor"
    for m in meshes:
        m.name = f"mixamo_skin_{m.name}"

    action = None
    anim_objs = []
    if baked:
        # Re-import with animation (same file) so motion is native to this mesh.
        _delete_objects(new_objs)
        before = set(bpy.data.objects)
        fbx_kwargs["use_anim"] = True
        import_fbx_on_scene_clock(filepath=str(character), **fbx_kwargs)
        new_objs = [o for o in bpy.data.objects if o not in before]
        armatures = [o for o in new_objs if o.type == "ARMATURE"]
        meshes = [o for o in new_objs if o.type == "MESH"]
        arm = armatures[0]
        arm.name = "mixamo_actor"
        for m in meshes:
            m.name = f"mixamo_skin_{m.name}"
        if arm.animation_data and arm.animation_data.action:
            action = arm.animation_data.action
    else:
        # Separate Walking FBX — same global_scale as character.
        before2 = set(bpy.data.objects)
        fbx_kwargs["use_anim"] = True
        import_fbx_on_scene_clock(filepath=str(anim), **fbx_kwargs)
        anim_objs = [o for o in bpy.data.objects if o not in before2]
        anim_arms = [o for o in anim_objs if o.type == "ARMATURE"]
        if anim_arms and anim_arms[0].animation_data and anim_arms[0].animation_data.action:
            action = anim_arms[0].animation_data.action

    if action is None:
        for a in bpy.data.actions:
            if "walk" in a.name.lower():
                action = a
                break
    if action is None and bpy.data.actions:
        action = bpy.data.actions[-1]
    if action is None:
        raise RuntimeError(f"No action in {anim}")

    muted, kept = mute_non_rotation(action)
    if arm.animation_data is None:
        arm.animation_data_create()
    arm.animation_data.action = action
    _delete_objects(anim_objs)

    # Clear residual pose locs/scales so only rotations drive the gait.
    for pb in arm.pose.bones:
        pb.location = (0.0, 0.0, 0.0)
        pb.scale = (1.0, 1.0, 1.0)

    for m in meshes:
        try:
            bpy.context.view_layer.objects.active = m
            bpy.ops.object.shade_smooth()
        except Exception:
            pass
        m.pass_index = 1
    ensure_materials(meshes)

    # Place XY + seat feet at rest frame
    scene = bpy.context.scene
    f0 = int(action.frame_range[0])
    scene.frame_set(f0)
    for pb in arm.pose.bones:
        pb.location = (0.0, 0.0, 0.0)
        pb.scale = (1.0, 1.0, 1.0)
    bpy.context.view_layer.update()
    arr = mesh_world_pts(meshes)
    if arr is None:
        raise RuntimeError("Mixamo skin empty after anim")
    if place_xy is not None:
        cx, cy = float(place_xy[0]), float(place_xy[1])
        cur = 0.5 * (arr.min(0)[:2] + arr.max(0)[:2])
        arm.location.x += cx - float(cur[0])
        arm.location.y += cy - float(cur[1])
    seat_feet(arm, meshes, float(floor_z))
    arr2 = mesh_world_pts(meshes)
    h2 = float(arr2[:, 2].max() - arr2[:, 2].min()) if arr2 is not None else -1
    print(
        f"[mixamo] arm={arm.name} meshes={len(meshes)} action={action.name} "
        f"fbx_scale={scale:.4f} muted={muted} kept_rot={kept} h={h2:.2f}",
        flush=True,
    )
    if arr2 is not None:
        print(
            f"[mixamo] skin_aabb min={arr2.min(0).round(2).tolist()} "
            f"max={arr2.max(0).round(2).tolist()}",
            flush=True,
        )
    return arm, meshes, scale, action


def set_actor_on_path(arm, meshes, xy, floor_z: float, yaw: float | None = None):
    """Place actor at path XY, optional yaw (radians about Z), seat feet."""
    import bpy

    for pb in arm.pose.bones:
        pb.location = (0.0, 0.0, 0.0)
        pb.scale = (1.0, 1.0, 1.0)
    bpy.context.view_layer.update()
    arr = mesh_world_pts(meshes)
    if arr is None:
        return
    cur = 0.5 * (arr.min(0)[:2] + arr.max(0)[:2])
    arm.location.x += float(xy[0]) - float(cur[0])
    arm.location.y += float(xy[1]) - float(cur[1])
    if yaw is not None:
        arm.rotation_euler[2] = float(yaw)
    bpy.context.view_layer.update()
    seat_feet(arm, meshes, float(floor_z))


# After Mixamo FBX import (automatic_bone_orientation=False), the visible
# character faces local −Y. Armature Z-yaw must map travel T so that
# R_z(yaw) @ (0, −1) == T_xy, i.e. yaw = atan2(tx, −ty).
# The old atan2(tx, ty)+π matched +Y travel but moonwalked on ±X travel.
MIXAMO_MESH_FORWARD_YAW_OFFSET = 0.0  # kept for callers; facing uses −Y formula


def face_yaw_from_tangent(tang_xy, *, mesh_forward: bool = True):
    import numpy as np

    t = np.asarray(tang_xy, dtype=np.float64)
    n = float(np.linalg.norm(t))
    if n < 1e-8:
        return 0.0
    t = t / n
    if mesh_forward:
        # Local −Y forward → world after Z yaw: (sin θ, −cos θ).
        yaw = float(math.atan2(t[0], -t[1]))
    else:
        # Path/+Y convention (no mesh correction).
        yaw = float(math.atan2(t[0], t[1]))
    yaw = (yaw + math.pi) % (2.0 * math.pi) - math.pi
    return yaw
