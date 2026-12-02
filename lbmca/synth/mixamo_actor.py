"""Shared Mixamo actor helpers for Blender synth scripts.

Uses FULL Mixamo pose (rotations + bone locations). Only hips root translation
is muted for in-place / path-driven locomotion — stripping other bone locations
is what caused Remy's noodle arms.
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
            anim.nla_tracks.remove(track)


def _action_span(action, max_action_span: int) -> tuple[float, float, float]:
    f0 = float(action.frame_range[0])
    f1 = min(float(action.frame_range[1]), f0 + max(1, int(max_action_span)))
    return f0, f1, max(1.0, f1 - f0)


def _add_looped_strip(track, action, name: str, start: float, end: float, f0: float, f1: float, span: float):
    """Place one or more NLA strips covering [start, end] at native 1:1 timing."""
    duration = max(float(end) - float(start), 1.0)
    strip = track.strips.new(name, int(start), action)
    strip.action_frame_start = f0
    strip.action_frame_end = f1
    strip.scale = 1.0
    strip.blend_type = "REPLACE"
    strip.influence = 1.0
    strip.frame_start = float(start)
    if duration > span + 0.5:
        try:
            strip.repeat = duration / span
            strip.frame_end = float(end)
            strip.extrapolation = "NOTHING"
            return [strip]
        except Exception:
            pass
        strip.frame_end = min(float(start) + span, float(end))
        strip.extrapolation = "NOTHING"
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
            more.extrapolation = "NOTHING"
            strips.append(more)
            t += span
            i += 1
        return strips
    strip.frame_end = float(end)
    strip.extrapolation = "HOLD_FORWARD"
    return [strip]


def configure_actor_nla_timing(
    arm,
    action,
    n_frames: int,
    max_action_span: int = 180,
    loop: bool = True,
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
    track = arm.animation_data.nla_tracks.new()
    track.name = "LB_TrajectoryTiming"
    f0, f1, span = _action_span(action, max_action_span)
    if loop:
        _add_looped_strip(
            track,
            action,
            f"LB_{action.name}",
            0.0,
            float(n_frames - 1),
            f0,
            f1,
            span,
        )
    else:
        strip = track.strips.new(f"LB_{action.name}", 0, action)
        strip.action_frame_start = f0
        strip.action_frame_end = f1
        strip.scale = 1.0
        strip.blend_type = "REPLACE"
        strip.influence = 1.0
        strip.frame_start = 0.0
        strip.frame_end = float(n_frames - 1)
        strip.extrapolation = "HOLD_FORWARD"
    bpy.context.view_layer.update()
    return {
        "action": action.name,
        "action_frame_start": f0,
        "action_frame_end": f1,
        "output_frame_start": 0,
        "output_frame_end": n_frames - 1,
        "loop": bool(loop),
        "native_span": span,
    }


def configure_actor_mode_nla(
    arm,
    *,
    emote_action,
    walk_action,
    modes: list[str],
    max_action_span: int = 180,
):
    """NLA strips that follow emote/walk mode segments on the shared clock."""
    import bpy

    n_frames = max(2, len(modes))
    _clear_lb_nla_tracks(arm)
    track = arm.animation_data.nla_tracks.new()
    track.name = "LB_TrajectoryTiming"
    emote_span = _action_span(emote_action, max_action_span)
    walk_span = _action_span(walk_action or emote_action, max_action_span)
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
        action = walk_action if mode == "walk" and walk_action is not None else emote_action
        f0, f1, span = walk_span if mode == "walk" and walk_action is not None else emote_span
        _add_looped_strip(
            track,
            action,
            f"LB_{mode}_{index}",
            float(index),
            float(max(end - 1, index)),
            f0,
            f1,
            span,
        )
        segments.append({"mode": mode, "start": index, "end": end - 1, "action": action.name})
        index = end
    bpy.context.view_layer.update()
    return {"segments": segments, "n_frames": n_frames}


def load_mixamo_action(anim: Path, global_scale: float = 1.0):
    """Import a Mixamo FBX solely for its action; discard temporary objects."""
    import bpy

    anim = Path(anim)
    before = set(bpy.data.objects)
    before_actions = set(bpy.data.actions)
    bpy.ops.import_scene.fbx(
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
    """Hit the top surface under the actor (rugs/raised floors), not just room z0.

    Disable Mixamo in the view layer so the ray doesn't hit the actor's own mesh.
    """
    import bpy
    from mathutils import Vector

    hidden = []
    for o in bpy.data.objects:
        if o.name.startswith("mixamo"):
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
            ok, loc, _n, _i, _obj, _m = bpy.context.scene.ray_cast(
                dg, o, Vector((0.0, 0.0, -1.0))
            )
            if ok and loc is not None:
                z = float(loc.z)
                # Reject tabletops / counters sitting well above the floor.
                if float(fallback_z) - 0.4 <= z <= float(fallback_z) + 0.35:
                    d = abs(z - float(fallback_z))
                    if d < best_d:
                        best_d = d
                        best = z
        return best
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


def seat_feet(arm, meshes, floor_z: float, eps: float = 0.03):
    """Lift/drop armature so feet sit on the floor under the actor."""
    import bpy

    # Tiny bias so soles clear z-fighting without floating.
    target = _raycast_floor_z(arm, floor_z) + 0.02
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
    bpy.ops.import_scene.fbx(filepath=str(character), **fbx_kwargs)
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
    bpy.ops.import_scene.fbx(filepath=str(character), **fbx_kwargs)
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
        bpy.ops.import_scene.fbx(filepath=str(character), **fbx_kwargs)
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
        bpy.ops.import_scene.fbx(filepath=str(anim), **fbx_kwargs)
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
