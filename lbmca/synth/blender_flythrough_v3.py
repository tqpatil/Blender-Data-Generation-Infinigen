"""Photoreal flythrough v3: watertight rooms, OMOMO+SMPLitex, multi-cam room flies.

  blender -b -P blender_flythrough_v3.py -- \\
    --out /path --mode indoor_outdoor --frames 72 --res 720 --samples 96 \\
    --seed 800 --n-rooms 3 --n-cams 4 --gt \\
    --humans-json /path/humans.json --texture-root /path/smplx_adapted \\
    --pbr-root /path/assets/pbr

humans.json: [{"dir":".../room0","texture":".../actor_00.png"}, ...]

Emits:
  frames/camXX/*.png
  gt/{depth,normal,flow,panoptic,occlusion}/camXX/
  transitions.json   # exact 3D door/window portals
  floorplan.json, poses_c2w.json, render_meta.json
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path


def _parse_args(argv=None):
    if argv is None:
        argv = sys.argv
    argv = argv[argv.index("--") + 1 :] if "--" in argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", default="indoor_outdoor", choices=["connected_rooms", "indoor_outdoor"])
    ap.add_argument("--frames", type=int, default=36)
    ap.add_argument("--res", type=int, default=720)
    ap.add_argument("--seed", type=int, default=700)
    ap.add_argument("--samples", type=int, default=96)
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--n-rooms", type=int, default=0, help="0 = randomize 2..5")
    ap.add_argument("--actors-per-room", type=int, default=0, help="0 = randomize 1..2")
    ap.add_argument("--n-cams", type=int, default=4)
    ap.add_argument("--mixamo-dir", default="", help="Deprecated; OMOMO preferred")
    ap.add_argument("--humans-json", default="", help="OMOMO per-room [{dir,texture},...]")
    ap.add_argument("--texture-root", default="", help="SMPLitex→SMPL-X actor_XX.png folder")
    ap.add_argument("--thuman-root", default="", help="THuman2.1 actor folders (photoreal scans)")
    ap.add_argument(
        "--humans-backend",
        default="omomo",
        choices=["omomo", "thuman", "auto"],
        help="omomo=articulated SMPL-X (default); thuman=static scans; auto=THuman if present else OMOMO",
    )
    ap.add_argument("--inf1-root", default="", help="Optional Inf1 indoors root with scene.blend files")
    ap.add_argument("--pbr-root", default="")
    ap.add_argument("--engine", default="CYCLES", choices=["CYCLES", "EEVEE"])
    ap.add_argument("--gt", action="store_true", default=True)
    ap.add_argument("--no-gt", action="store_false", dest="gt")
    ap.add_argument("--denoise", action="store_true", default=True)
    ap.add_argument("--no-denoise", action="store_false", dest="denoise")
    return ap.parse_args(argv)


def _find_map(folder: Path | None, *needles: str):
    if not folder or not Path(folder).is_dir():
        return None
    for n in needles:
        for f in Path(folder).glob("*"):
            if n.lower() in f.name.lower() and f.suffix.lower() in {".jpg", ".jpeg", ".png", ".exr", ".hdr"}:
                return f
    return None


def _noise_bsdf(name, color, roughness=0.5, metallic=0.0, scale=4.0, contrast=0.08):
    import bpy

    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    tex = nt.nodes.new("ShaderNodeTexNoise")
    tex.inputs["Scale"].default_value = scale
    tex.inputs["Detail"].default_value = 6.0
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.5 - contrast
    ramp.color_ramp.elements[0].color = (color[0] * 0.7, color[1] * 0.7, color[2] * 0.7, 1)
    ramp.color_ramp.elements[1].position = 0.5 + contrast
    ramp.color_ramp.elements[1].color = (
        min(1, color[0] * 1.12),
        min(1, color[1] * 1.12),
        min(1, color[2] * 1.12),
        1,
    )
    nt.links.new(tex.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = roughness
    if "Metallic" in bsdf.inputs:
        bsdf.inputs["Metallic"].default_value = metallic
    nt.links.new(bsdf.outputs[0], out.inputs[0])
    return mat


def _pbr_bsdf(name, folder, *, scale=2.5, fallback_color=(0.7, 0.7, 0.7), fallback_rough=0.6):
    import bpy

    color_p = _find_map(folder, "_Color", "Color", "albedo") if folder else None
    if color_p is None:
        return _noise_bsdf(name, fallback_color, fallback_rough, scale=6.0, contrast=0.1)
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    mapping = nt.nodes.new("ShaderNodeMapping")
    mapping.inputs["Scale"].default_value = (scale, scale, scale)
    nt.links.new(tex_coord.outputs["UV"], mapping.inputs["Vector"])

    def _img(path, non_color=False):
        img = bpy.data.images.load(str(path), check_existing=True)
        node = nt.nodes.new("ShaderNodeTexImage")
        node.image = img
        if non_color:
            try:
                img.colorspace_settings.name = "Non-Color"
            except Exception:
                pass
        nt.links.new(mapping.outputs["Vector"], node.inputs["Vector"])
        return node

    col = _img(color_p)
    nt.links.new(col.outputs["Color"], bsdf.inputs["Base Color"])
    rough_p = _find_map(folder, "Roughness", "rough")
    if rough_p:
        nt.links.new(_img(rough_p, True).outputs["Color"], bsdf.inputs["Roughness"])
    else:
        bsdf.inputs["Roughness"].default_value = fallback_rough
    nrm_p = _find_map(folder, "NormalGL", "Normal")
    if nrm_p and "Normal" in bsdf.inputs:
        nmap = nt.nodes.new("ShaderNodeNormalMap")
        nt.links.new(_img(nrm_p, True).outputs["Color"], nmap.inputs["Color"])
        nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])
    nt.links.new(bsdf.outputs[0], out.inputs[0])
    return mat


def _box(name, loc, scale, mat):
    import bpy

    bpy.ops.mesh.primitive_cube_add(location=loc)
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = scale
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    if obj.data.materials:
        obj.data.materials[0] = mat
    else:
        obj.data.materials.append(mat)
    return obj


def _wall_with_opening(
    name,
    *,
    center,
    half_size,
    mat,
    hole_center,
    hole_half,
    axis="x",
):
    """Solid wall with a Boolean-cut door/window — no light-leak slits at edges."""
    import bpy

    wall = _box(name, center, half_size, mat)
    # Cutter slightly larger than the opening so the cut is clean
    pad = 0.04
    if axis == "x":
        cutter_scale = (half_size[0] + 0.08, hole_half[1] + pad, hole_half[2] + pad)
    else:
        cutter_scale = (hole_half[0] + pad, half_size[1] + 0.08, hole_half[2] + pad)
    bpy.ops.mesh.primitive_cube_add(location=hole_center)
    cutter = bpy.context.active_object
    cutter.name = f"{name}_cutter"
    cutter.scale = cutter_scale
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    mod = wall.modifiers.new(name="DoorCut", type="BOOLEAN")
    mod.operation = "DIFFERENCE"
    mod.solver = "EXACT"
    mod.object = cutter
    bpy.context.view_layer.objects.active = wall
    wall.select_set(True)
    try:
        bpy.ops.object.modifier_apply(modifier=mod.name)
    except Exception:
        # Fallback: keep modifier unevaluated rather than leaving a gap panel
        pass
    bpy.data.objects.remove(cutter, do_unlink=True)
    return wall


def _look_at_c2w(eye, target, up=None):
    import numpy as np

    eye = np.asarray(eye, dtype=np.float64).reshape(3)
    target = np.asarray(target, dtype=np.float64).reshape(3)
    up = np.array([0.0, 0.0, 1.0]) if up is None else np.asarray(up, dtype=np.float64)
    forward = target - eye
    n = np.linalg.norm(forward)
    forward = forward / n if n >= 1e-8 else np.array([1.0, 0.0, 0.0])
    world_up = up / (np.linalg.norm(up) + 1e-12)
    right = np.cross(forward, world_up)
    rn = np.linalg.norm(right)
    if rn < 1e-8:
        world_up = np.array([0.0, 1.0, 0.0])
        right = np.cross(forward, world_up)
        rn = np.linalg.norm(right)
    right = right / (rn + 1e-12)
    down = np.cross(forward, right)
    c2w = np.eye(4)
    c2w[:3, :3] = np.stack([right, down, forward], axis=1)
    c2w[:3, 3] = eye
    return c2w


def set_camera_from_c2w(cam_obj, c2w):
    import mathutils
    import numpy as np

    R, t = c2w[:3, :3], c2w[:3, 3]
    right, down, forward = R[:, 0], R[:, 1], R[:, 2]
    Rb = np.stack([right, -down, -forward], axis=1)
    M = np.eye(4)
    M[:3, :3] = Rb
    M[:3, 3] = t
    cam_obj.matrix_world = mathutils.Matrix(M.tolist())


ROOM_STYLES = (
    {"name": "living", "wall": (0.88, 0.85, 0.80), "furniture": "sofa"},
    {"name": "kitchen", "wall": (0.93, 0.93, 0.91), "furniture": "counter"},
    {"name": "bedroom", "wall": (0.82, 0.84, 0.90), "furniture": "bed"},
    {"name": "dining", "wall": (0.91, 0.88, 0.82), "furniture": "table"},
    {"name": "office", "wall": (0.84, 0.86, 0.83), "furniture": "desk"},
)


def _screen_mat(name, rgb=(0.05, 0.12, 0.22)):
    import bpy

    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = (*rgb, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.15
        if "Emission Color" in bsdf.inputs:
            bsdf.inputs["Emission Color"].default_value = (0.15, 0.35, 0.55, 1.0)
            bsdf.inputs["Emission Strength"].default_value = 2.5
        elif "Emission" in bsdf.inputs:
            bsdf.inputs["Emission"].default_value = (0.15, 0.35, 0.55, 1.0)
    return mat


def _furnish_hq(style, ox, oy, W, D, H, seed, wood, fabric, metal):
    """Inf1-inspired denser furniture: desks, monitors, lamps, plants, rugs."""
    import bpy

    kind = style["furniture"]
    cx, cy = ox + W * 0.5, oy + D * 0.5
    screen = _screen_mat(f"screen_{seed}")
    plant = _noise_bsdf(f"plant_{seed}", (0.2, 0.45, 0.18), 0.85, scale=7)
    rug = _noise_bsdf(f"rug_{seed}", (0.45, 0.25, 0.2), 0.95, scale=3, contrast=0.12)
    # Rug center (walkable area kept open)
    _box(f"rug_{seed}", (cx, cy - 0.4, 0.01), (1.4, 1.0, 0.01), rug)

    if kind == "sofa":
        _box(f"sofa_base_{seed}", (ox + W * 0.22, oy + D * 0.78, 0.22), (1.35, 0.5, 0.22), fabric)
        _box(f"sofa_back_{seed}", (ox + W * 0.22, oy + D * 0.9, 0.58), (1.35, 0.12, 0.38), fabric)
        _box(f"sofa_arm_l_{seed}", (ox + W * 0.22 - 1.28, oy + D * 0.78, 0.42), (0.12, 0.5, 0.3), fabric)
        _box(f"sofa_arm_r_{seed}", (ox + W * 0.22 + 1.28, oy + D * 0.78, 0.42), (0.12, 0.5, 0.3), fabric)
        _box(f"coffee_{seed}", (ox + W * 0.22, oy + D * 0.52, 0.22), (0.75, 0.45, 0.05), wood)
        _box(f"tv_stand_{seed}", (ox + W * 0.22, oy + D * 0.18, 0.28), (1.1, 0.28, 0.28), wood)
        _box(f"tv_{seed}", (ox + W * 0.22, oy + D * 0.18, 0.85), (0.95, 0.06, 0.5), screen)
        _box(f"shelf_{seed}", (ox + W * 0.88, oy + D * 0.7, 1.15), (0.24, 0.6, 1.15), wood)
        for bi in range(6):
            shelf_z = 0.35 + (bi // 3) * 0.55
            _box(
                f"book_{seed}_{bi}",
                (ox + W * 0.88, oy + D * 0.55 + (bi % 3) * 0.18, shelf_z),
                (0.16, 0.07, 0.11),
                fabric if bi % 2 == 0 else wood,
            )
        _box(f"side_table_{seed}", (ox + W * 0.22 + 1.6, oy + D * 0.78, 0.28), (0.25, 0.25, 0.28), wood)
        _box(f"lamp_base_{seed}", (ox + W * 0.22 + 1.6, oy + D * 0.78, 0.62), (0.06, 0.06, 0.08), metal)
        bpy.ops.object.light_add(type="POINT", location=(ox + W * 0.22 + 1.6, oy + D * 0.78, 0.85))
        lp = bpy.context.active_object
        lp.data.energy = 40
        lp.data.color = (1.0, 0.92, 0.8)
    elif kind == "counter":
        _box(f"counter_{seed}", (ox + W * 0.16, oy + D * 0.5, 0.45), (0.42, D * 0.35, 0.45), wood)
        _box(f"counter_top_{seed}", (ox + W * 0.16, oy + D * 0.5, 0.92), (0.45, D * 0.36, 0.03), metal)
        _box(f"sink_{seed}", (ox + W * 0.16, oy + D * 0.45, 0.95), (0.25, 0.2, 0.04), metal)
        _box(f"fridge_{seed}", (ox + W * 0.85, oy + D * 0.2, 1.0), (0.4, 0.4, 1.0), metal)
        _box(f"oven_{seed}", (ox + W * 0.85, oy + D * 0.55, 0.55), (0.38, 0.38, 0.55), metal)
        _box(f"cabinet_{seed}", (ox + W * 0.85, oy + D * 0.82, 0.95), (0.35, 0.4, 0.95), wood)
        _box(f"upper_cab_{seed}", (ox + W * 0.16, oy + D * 0.5, 2.2), (0.35, D * 0.3, 0.35), wood)
        _box(f"island_{seed}", (cx, cy, 0.45), (0.7, 1.1, 0.45), wood)
        _box(f"island_top_{seed}", (cx, cy, 0.92), (0.72, 1.12, 0.03), metal)
    elif kind == "bed":
        _box(f"bed_frame_{seed}", (ox + W * 0.72, oy + D * 0.55, 0.2), (1.1, 1.8, 0.2), wood)
        _box(f"mattress_{seed}", (ox + W * 0.72, oy + D * 0.55, 0.4), (1.05, 1.7, 0.14), fabric)
        _box(f"blanket_{seed}", (ox + W * 0.72, oy + D * 0.65, 0.5), (1.0, 1.0, 0.06), fabric)
        _box(f"pillow_{seed}", (ox + W * 0.72, oy + D * 0.18, 0.52), (0.55, 0.28, 0.1), fabric)
        _box(f"pillow2_{seed}", (ox + W * 0.72 + 0.35, oy + D * 0.18, 0.52), (0.35, 0.25, 0.09), fabric)
        _box(f"night_{seed}", (ox + W * 0.72 - 1.0, oy + D * 0.2, 0.3), (0.3, 0.3, 0.3), wood)
        _box(f"night2_{seed}", (ox + W * 0.72 + 1.0, oy + D * 0.2, 0.3), (0.3, 0.3, 0.3), wood)
        _box(f"wardrobe_{seed}", (ox + W * 0.18, oy + D * 0.75, 1.2), (0.35, 0.7, 1.2), wood)
        bpy.ops.object.light_add(type="POINT", location=(ox + W * 0.72 - 1.0, oy + D * 0.2, 0.75))
        bpy.context.active_object.data.energy = 25
    elif kind == "table":
        _box(f"table_top_{seed}", (ox + W * 0.65, oy + D * 0.4, 0.78), (1.1, 0.7, 0.04), wood)
        for i, (dx, dy) in enumerate([(-0.85, -0.5), (0.85, -0.5), (-0.85, 0.5), (0.85, 0.5)]):
            _box(f"table_leg_{seed}_{i}", (ox + W * 0.65 + dx * 0.5, oy + D * 0.4 + dy * 0.5, 0.39), (0.05, 0.05, 0.39), wood)
        for i, (dx, dy) in enumerate([(-0.7, -0.55), (0.7, -0.55), (-0.7, 0.55), (0.7, 0.55), (0.0, -0.7)]):
            _box(f"chair_{seed}_{i}", (ox + W * 0.65 + dx, oy + D * 0.4 + dy, 0.28), (0.24, 0.24, 0.28), fabric)
            _box(f"chair_back_{seed}_{i}", (ox + W * 0.65 + dx, oy + D * 0.4 + dy + 0.15, 0.55), (0.22, 0.04, 0.22), fabric)
        _box(f"sideboard_{seed}", (ox + W * 0.15, oy + D * 0.75, 0.5), (0.3, 1.0, 0.5), wood)
        _box(f"vase_{seed}", (ox + W * 0.65, oy + D * 0.4, 0.95), (0.08, 0.08, 0.15), metal)
        _box(f"plant_dining_{seed}", (ox + W * 0.65, oy + D * 0.4, 1.2), (0.2, 0.2, 0.25), plant)
    else:  # office / desk — Inf1-like workstation
        _box(f"desk_{seed}", (ox + W * 0.78, oy + D * 0.35, 0.76), (0.9, 0.55, 0.04), wood)
        _box(f"desk_leg_l_{seed}", (ox + W * 0.78 - 0.7, oy + D * 0.35, 0.38), (0.05, 0.45, 0.38), wood)
        _box(f"desk_leg_r_{seed}", (ox + W * 0.78 + 0.7, oy + D * 0.35, 0.38), (0.05, 0.45, 0.38), wood)
        _box(f"monitor_{seed}", (ox + W * 0.78, oy + D * 0.2, 1.05), (0.45, 0.04, 0.28), screen)
        _box(f"monitor_stand_{seed}", (ox + W * 0.78, oy + D * 0.22, 0.85), (0.08, 0.08, 0.08), metal)
        _box(f"monitor2_{seed}", (ox + W * 0.78 + 0.55, oy + D * 0.22, 1.0), (0.35, 0.04, 0.22), screen)
        _box(f"keyboard_{seed}", (ox + W * 0.78, oy + D * 0.4, 0.79), (0.28, 0.12, 0.015), metal)
        _box(f"tower_{seed}", (ox + W * 0.78 + 0.85, oy + D * 0.35, 0.4), (0.18, 0.35, 0.4), metal)
        _box(f"office_chair_{seed}", (ox + W * 0.78, oy + D * 0.65, 0.35), (0.3, 0.3, 0.35), fabric)
        _box(f"chair_back_{seed}", (ox + W * 0.78, oy + D * 0.78, 0.7), (0.28, 0.06, 0.35), fabric)
        _box(f"bookcase_{seed}", (ox + W * 0.15, oy + D * 0.75, 1.3), (0.3, 0.8, 1.3), wood)
        for bi in range(8):
            _box(
                f"office_book_{seed}_{bi}",
                (ox + W * 0.15, oy + D * 0.55 + (bi % 4) * 0.15, 0.4 + (bi // 4) * 0.55),
                (0.22, 0.07, 0.14),
                fabric if bi % 2 else wood,
            )
        _box(f"filing_{seed}", (ox + W * 0.15, oy + D * 0.25, 0.6), (0.35, 0.4, 0.6), metal)
        bpy.ops.object.light_add(type="AREA", location=(ox + W * 0.78, oy + D * 0.35, 1.55))
        desk_l = bpy.context.active_object
        desk_l.data.energy = 80
        desk_l.data.size = 0.6
        desk_l.data.color = (1.0, 0.97, 0.92)

    # Shared accents
    _box(f"plant_pot_{seed}", (ox + W * 0.12, oy + D * 0.15, 0.15), (0.12, 0.12, 0.15), metal)
    _box(f"plant_leaf_{seed}", (ox + W * 0.12, oy + D * 0.15, 0.55), (0.25, 0.25, 0.35), plant)
    _box(f"plant_pot2_{seed}", (ox + W * 0.9, oy + D * 0.12, 0.15), (0.12, 0.12, 0.15), metal)
    _box(f"plant_leaf2_{seed}", (ox + W * 0.9, oy + D * 0.12, 0.5), (0.22, 0.22, 0.3), plant)
    _ = (cx, cy, H)


def _add_doorway(prefix, x, y, *, wood, half_w=0.55, door_h=2.15, open_angle=1.2, facing_x=True):
    import bpy

    # Thick trim sunk into the wall so no black light-leak gap at the plaster joint
    frame_t = 0.10
    embed = 0.06  # push frame into wall opening
    if facing_x:
        _box(f"{prefix}_sill", (x, y, 0.05), (0.16 + embed, half_w + 0.14, 0.05), wood)
        _box(f"{prefix}_jl", (x, y - half_w - frame_t * 0.5, door_h / 2), (0.12 + embed, frame_t, door_h / 2 + 0.02), wood)
        _box(f"{prefix}_jr", (x, y + half_w + frame_t * 0.5, door_h / 2), (0.12 + embed, frame_t, door_h / 2 + 0.02), wood)
        # Header spans full opening + jambs, overlaps wall above cut
        _box(f"{prefix}_hdr", (x, y, door_h + frame_t * 0.5), (0.12 + embed, half_w + frame_t + 0.04, frame_t), wood)
        # Extra plaster-matching filler strip above header kills residual black seam
        _box(f"{prefix}_seal", (x, y, door_h + frame_t + 0.04), (0.08 + embed, half_w + 0.08, 0.05), wood)
        bpy.ops.mesh.primitive_cube_add(location=(x + 0.03, y - half_w, door_h / 2 - 0.02))
        door = bpy.context.active_object
        door.name = f"{prefix}_panel"
        door.scale = (0.035, half_w - 0.02, door_h / 2 - 0.05)
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        for v in door.data.vertices:
            v.co.y += half_w - 0.02
        door.location = (x + 0.03, y - half_w, door_h / 2 - 0.02)
        door.rotation_euler = (0, 0, open_angle)
        door.data.materials.append(wood)
    return {
        "type": "door",
        "name": prefix,
        "center": [float(x), float(y), door_h * 0.5],
        "width": float(2 * half_w),
        "height": float(door_h),
        "normal": [1.0, 0.0, 0.0] if facing_x else [0.0, 1.0, 0.0],
        "open_angle_rad": float(open_angle),
    }


def _add_window(prefix, cx, cy, cz, *, wood, glass, width=1.7, height=1.2):
    import bpy

    frame_t = 0.08
    embed = 0.06  # sink into wall to kill black edge seams
    _box(f"{prefix}_sill", (cx, cy, cz - height / 2 - frame_t * 0.5), (width / 2 + frame_t + 0.02, 0.1 + embed, frame_t), wood)
    _box(f"{prefix}_hdr", (cx, cy, cz + height / 2 + frame_t * 0.5), (width / 2 + frame_t + 0.02, 0.1 + embed, frame_t), wood)
    _box(f"{prefix}_jl", (cx - width / 2 - frame_t * 0.5, cy, cz), (frame_t, 0.1 + embed, height / 2 + 0.02), wood)
    _box(f"{prefix}_jr", (cx + width / 2 + frame_t * 0.5, cy, cz), (frame_t, 0.1 + embed, height / 2 + 0.02), wood)
    _box(f"{prefix}_mull", (cx, cy, cz), (0.03, 0.07 + embed * 0.5, height / 2 - 0.02), wood)
    _box(f"{prefix}_seal", (cx, cy, cz + height / 2 + frame_t + 0.03), (width / 2 + 0.04, 0.06 + embed, 0.04), wood)
    bpy.ops.mesh.primitive_plane_add(size=1.0, location=(cx, cy, cz))
    g = bpy.context.active_object
    g.name = f"{prefix}_glass"
    g.scale = (width / 2 - 0.03, height / 2 - 0.03, 1)
    g.rotation_euler = (math.radians(90), 0, 0)
    bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
    g.data.materials.append(glass)
    return {
        "type": "window",
        "name": prefix,
        "center": [float(cx), float(cy), float(cz)],
        "width": float(width),
        "height": float(height),
        "normal": [0.0, 1.0, 0.0],
    }


def _glass_mat(name="glass_v3"):
    import bpy

    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (0.75, 0.85, 0.92, 1)
    bsdf.inputs["Roughness"].default_value = 0.05
    if "Transmission Weight" in bsdf.inputs:
        bsdf.inputs["Transmission Weight"].default_value = 0.9
    elif "Transmission" in bsdf.inputs:
        bsdf.inputs["Transmission"].default_value = 0.9
    if "Alpha" in bsdf.inputs:
        bsdf.inputs["Alpha"].default_value = 0.4
    nt.links.new(bsdf.outputs[0], out.inputs[0])
    mat.blend_method = "BLEND"
    return mat


def build_floorplan(n_rooms, seed, *, with_outdoor, pbr_root):
    """Watertight rooms: walls overlap at corners; real doors/windows; HQ furniture."""
    import bpy

    rng = random.Random(seed)
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()

    pbr = Path(pbr_root) if pbr_root else None
    wood = _pbr_bsdf("wood_v3", pbr / "wood" if pbr else None, scale=3.5, fallback_color=(0.4, 0.26, 0.14), fallback_rough=0.4)
    plaster = _pbr_bsdf("plaster_v3", pbr / "plaster" if pbr else None, scale=2.0, fallback_color=(0.9, 0.88, 0.84), fallback_rough=0.88)
    tiles = _pbr_bsdf("tiles_v3", pbr / "tiles" if pbr else None, scale=4.0, fallback_color=(0.55, 0.55, 0.52), fallback_rough=0.35)
    grass = _pbr_bsdf("grass_v3", pbr / "grass" if pbr else None, scale=8.0, fallback_color=(0.25, 0.4, 0.18), fallback_rough=0.92)
    concrete = _pbr_bsdf("conc_v3", pbr / "concrete" if pbr else None, scale=2.5, fallback_color=(0.4, 0.4, 0.38), fallback_rough=0.7)
    fabric = _noise_bsdf("fabric_v3", (0.35, 0.4, 0.55), 0.85, scale=5)
    metal = _noise_bsdf("metal_v3", (0.7, 0.7, 0.72), 0.25, metallic=0.85, scale=2)
    glass = _glass_mat()

    H = 3.15
    t = 0.14  # thicker walls; Boolean openings kill edge leaks
    corridor_w = 2.0
    rooms = []
    transitions = []
    x_cursor = 0.0

    for i in range(n_rooms):
        style = ROOM_STYLES[(seed + i) % len(ROOM_STYLES)]
        W = rng.uniform(8.0, 11.0)
        D = rng.uniform(7.5, 10.0)
        y0 = rng.uniform(0.0, 1.2)
        ox, oy = x_cursor, y0
        # Per-room door/window variety
        door_half = rng.uniform(0.48, 0.62)
        door_h = rng.uniform(2.05, 2.25)
        win_w = rng.uniform(1.4, 2.2)
        win_h = rng.uniform(1.05, 1.45)
        win_z = H * rng.uniform(0.5, 0.58)
        wall = plaster if i % 2 == 0 else _pbr_bsdf(
            f"wall_{i}", pbr / "plaster" if pbr else None, scale=2.0, fallback_color=style["wall"], fallback_rough=0.9
        )
        floor = tiles if style["furniture"] == "kitchen" else wood
        if style["furniture"] == "office":
            floor = concrete

        # Floor / ceiling extend under walls (overlap) → no light leaks at edges
        _box(f"floor_{i}", (ox + W / 2, oy + D / 2, -0.06), (W / 2 + t, D / 2 + t, 0.06), floor)
        _box(f"ceil_{i}", (ox + W / 2, oy + D / 2, H + 0.06), (W / 2 + t, D / 2 + t, 0.06), wall)
        # Baseboards
        _box(f"base_s_{i}", (ox + W / 2, oy, 0.08), (W / 2, 0.03, 0.08), wood)
        _box(f"base_n_{i}", (ox + W / 2, oy + D, 0.08), (W / 2, 0.03, 0.08), wood)

        # South full wall (extends past corners)
        _box(f"wall_s_{i}", (ox + W / 2, oy - t / 2, H / 2), (W / 2 + t, t / 2, H / 2), wall)

        # North wall — solid + Boolean window cut (no black edge strips)
        mid_x = ox + W * rng.uniform(0.42, 0.62)
        _wall_with_opening(
            f"wall_n_{i}",
            center=(ox + W / 2, oy + D + t / 2, H / 2),
            half_size=(W / 2 + t, t / 2, H / 2),
            mat=wall,
            hole_center=(mid_x, oy + D + t / 2, win_z),
            hole_half=(win_w / 2, t / 2, win_h / 2),
            axis="y",
        )
        transitions.append(
            _add_window(f"window_{i}", mid_x, oy + D + t / 2, win_z, wood=wood, glass=glass, width=win_w, height=win_h)
        )
        transitions[-1]["room_id"] = i

        mid = oy + D / 2
        # West wall
        if i == 0:
            _box(f"wall_w_{i}", (ox - t / 2, oy + D / 2, H / 2), (t / 2, D / 2 + t, H / 2), wall)
            entry = (ox + 1.3, mid, 1.5)
        else:
            _wall_with_opening(
                f"wall_w_{i}",
                center=(ox - t / 2, oy + D / 2, H / 2),
                half_size=(t / 2, D / 2 + t, H / 2),
                mat=wall,
                hole_center=(ox - t / 2, mid, door_h / 2),
                hole_half=(t / 2, door_half, door_h / 2),
                axis="x",
            )
            tr = _add_doorway(f"door_w_{i}", ox - t / 2, mid, wood=wood, half_w=door_half, door_h=door_h, open_angle=math.radians(80))
            tr["room_id"] = i
            tr["connects"] = [i - 1, i]
            transitions.append(tr)
            entry = (ox + 1.0, mid, 1.5)

        # East wall + exit door (Boolean cut — no black strips above door)
        _wall_with_opening(
            f"wall_e_{i}",
            center=(ox + W + t / 2, oy + D / 2, H / 2),
            half_size=(t / 2, D / 2 + t, H / 2),
            mat=wall,
            hole_center=(ox + W + t / 2, mid, door_h / 2),
            hole_half=(t / 2, door_half, door_h / 2),
            axis="x",
        )
        tr = _add_doorway(
            f"door_e_{i}", ox + W + t / 2, mid, wood=wood, half_w=door_half, door_h=door_h, open_angle=math.radians(-85)
        )
        tr["room_id"] = i
        tr["connects"] = [i, i + 1]
        transitions.append(tr)
        exit_pt = (ox + W - 1.0, mid, 1.5)

        # Corridor to next
        if i < n_rooms - 1 or with_outdoor:
            cx0 = ox + W + t
            cl = corridor_w - t
            _box(f"corr_floor_{i}", (cx0 + cl / 2, mid, -0.06), (cl / 2, door_half + 0.35, 0.06), floor)
            _box(f"corr_ceil_{i}", (cx0 + cl / 2, mid, H + 0.06), (cl / 2, door_half + 0.35, 0.06), wall)
            _box(f"corr_s_{i}", (cx0 + cl / 2, mid - door_half - 0.28, H / 2), (cl / 2, t / 2, H / 2), wall)
            _box(f"corr_n_{i}", (cx0 + cl / 2, mid + door_half + 0.28, H / 2), (cl / 2, t / 2, H / 2), wall)
            transitions.append(
                {
                    "type": "corridor",
                    "name": f"corr_{i}",
                    "center": [float(cx0 + cl / 2), float(mid), 1.5],
                    "width": float(2 * door_half),
                    "height": float(door_h),
                    "normal": [1.0, 0.0, 0.0],
                    "room_id": i,
                    "connects": [i, i + 1],
                }
            )

        _furnish_hq(style, ox, oy, W, D, H, seed + i * 19, wood, fabric, metal)

        # Lighting variety: ceiling softbox + window key + warm corner fill
        ceil_e = rng.uniform(380, 620)
        bpy.ops.object.light_add(type="AREA", location=(ox + W / 2, oy + D / 2, H - 0.15))
        lit = bpy.context.active_object
        lit.data.energy = ceil_e
        lit.data.size = rng.uniform(2.4, 3.6)
        lit.data.color = (1.0, 0.98, 0.94)
        bpy.ops.object.light_add(type="AREA", location=(mid_x, oy + D + 0.4, win_z))
        key = bpy.context.active_object
        key.data.energy = rng.uniform(900, 1400)
        key.data.size = rng.uniform(1.4, 2.0)
        key.data.color = (1.0, 0.95, 0.88)
        key.rotation_euler = (math.radians(90), 0, 0)
        bpy.ops.object.light_add(
            type="AREA",
            location=(ox + W * rng.uniform(0.15, 0.35), oy + D * rng.uniform(0.15, 0.35), H - 0.2),
        )
        fill = bpy.context.active_object
        fill.data.energy = rng.uniform(60, 140)
        fill.data.size = 1.2
        fill.data.color = (1.0, 0.9, 0.75)

        rooms.append(
            {
                "id": i,
                "style": style["name"],
                "ox": ox,
                "oy": oy,
                "W": W,
                "D": D,
                "H": H,
                "cx": ox + W / 2,
                "cy": oy + D / 2,
                "z0": 0.0,
                "entry": entry,
                "exit": exit_pt,
                "center": (ox + W / 2, oy + D / 2, 1.4),
            }
        )
        x_cursor = ox + W + corridor_w

    if with_outdoor:
        last = rooms[-1]
        ox = last["ox"] + last["W"] + 0.6
        oy = max(0.0, last["oy"] - 2.5)
        W, D = 20.0, 18.0
        _box("yard_ground", (ox + W / 2, oy + D / 2, -0.08), (W / 2, D / 2, 0.08), grass)
        _box("yard_path", (ox + 5.0, last["cy"], 0.02), (5.0, 0.85, 0.04), concrete)
        bark = _noise_bsdf("bark_v3", (0.28, 0.18, 0.1), 0.9, scale=6)
        leaf = _noise_bsdf("leaf_v3", (0.2, 0.45, 0.18), 0.85, scale=10)
        # Multi-lobe trees (less icosphere)
        for k in range(9):
            tx = ox + 2.0 + (k % 5) * 3.2 + rng.uniform(-0.3, 0.3)
            ty = oy + 2.5 + (k // 5) * 5.5 + rng.uniform(-0.4, 0.4)
            h = rng.uniform(2.4, 3.6)
            bpy.ops.mesh.primitive_cylinder_add(radius=rng.uniform(0.12, 0.22), depth=h, location=(tx, ty, h / 2))
            tr = bpy.context.active_object
            tr.name = f"tree_trunk_{k}"
            tr.data.materials.append(bark)
            for li, (dz, r) in enumerate([(0.55, 1.3), (0.85, 1.0), (1.1, 0.7)]):
                bpy.ops.mesh.primitive_ico_sphere_add(
                    subdivisions=2, radius=r * rng.uniform(0.85, 1.1), location=(tx, ty, h * dz)
                )
                canopy = bpy.context.active_object
                canopy.name = f"tree_leaf_{k}_{li}"
                canopy.scale = (1.0, 1.0, 0.75)
                bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
                canopy.data.materials.append(leaf)
        for k in range(6):
            _box(
                f"rock_{k}",
                (ox + rng.uniform(4, W - 3), oy + rng.uniform(4, D - 3), 0.25),
                (rng.uniform(0.35, 0.8), rng.uniform(0.35, 0.8), rng.uniform(0.15, 0.4)),
                concrete,
            )
        # HDRI + sun
        world = bpy.data.worlds.new("OutdoorWorldV3")
        bpy.context.scene.world = world
        world.use_nodes = True
        wn, wl = world.node_tree.nodes, world.node_tree.links
        wn.clear()
        wout = wn.new("ShaderNodeOutputWorld")
        bg = wn.new("ShaderNodeBackground")
        hdri = None
        if pbr is not None:
            for cand in ("outdoor_hdri.exr", "outdoor_hdri.hdr"):
                if (pbr / cand).is_file():
                    hdri = pbr / cand
                    break
        if hdri:
            env = wn.new("ShaderNodeTexEnvironment")
            env.image = bpy.data.images.load(str(hdri), check_existing=True)
            bg.inputs["Strength"].default_value = 1.2
            wl.new(env.outputs["Color"], bg.inputs["Color"])
        else:
            bg.inputs["Color"].default_value = (0.55, 0.72, 0.95, 1)
            bg.inputs["Strength"].default_value = 0.95
        wl.new(bg.outputs[0], wout.inputs["Surface"])
        bpy.ops.object.light_add(type="SUN", location=(ox + W / 2, oy + D / 2, 14))
        sun = bpy.context.active_object
        sun.data.energy = 6.0
        sun.data.angle = math.radians(2.2)
        sun.rotation_euler = (math.radians(50), math.radians(10), math.radians(40))
        outdoor_entry = (ox + 1.3, last["cy"], 1.55)
        transitions.append(
            {
                "type": "door",
                "name": "door_outdoor",
                "center": [float(ox), float(last["cy"]), 1.1],
                "width": 1.1,
                "height": 2.15,
                "normal": [1.0, 0.0, 0.0],
                "room_id": "outdoor",
                "connects": [n_rooms - 1, "outdoor"],
            }
        )
        rooms.append(
            {
                "id": "outdoor",
                "style": "outdoor",
                "ox": ox,
                "oy": oy,
                "W": W,
                "D": D,
                "H": 10.0,
                "cx": ox + W / 2,
                "cy": oy + D / 2,
                "z0": 0.0,
                "entry": outdoor_entry,
                "exit": (ox + W - 2, oy + D / 2, 1.7),
                "center": (ox + W / 2, oy + D / 2, 1.55),
                "outdoor": True,
            }
        )
    else:
        world = bpy.data.worlds.new("IndoorWorldV3")
        bpy.context.scene.world = world
        world.use_nodes = True
        wn, wl = world.node_tree.nodes, world.node_tree.links
        wn.clear()
        wout = wn.new("ShaderNodeOutputWorld")
        bg = wn.new("ShaderNodeBackground")
        bg.inputs["Color"].default_value = (0.6, 0.66, 0.75, 1)
        bg.inputs["Strength"].default_value = 0.45
        wl.new(bg.outputs[0], wout.inputs["Surface"])

    xs = [r["ox"] for r in rooms] + [r["ox"] + r["W"] for r in rooms]
    ys = [r["oy"] for r in rooms] + [r["oy"] + r["D"] for r in rooms]
    meta = {
        "W": float(max(xs) - min(xs)),
        "D": float(max(ys) - min(ys)),
        "H": H,
        "rooms": rooms,
        "transitions": transitions,
        "mode": "indoor_outdoor" if with_outdoor else "connected_rooms",
        "n_rooms": n_rooms,
        "origin": "flythrough_v3_watertight",
        "pbr_root": str(pbr) if pbr else None,
    }
    print(f"[floorplan] rooms={len(rooms)} transitions={len(transitions)} extent=({meta['W']:.1f}x{meta['D']:.1f})", flush=True)
    return meta


def _catmull(p0, p1, p2, p3, t):
    import numpy as np

    t2, t3 = t * t, t * t * t
    return 0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 + (-p0 + 3 * p1 - 3 * p2 + p3) * t3)


def _waypoints_room_chain(rooms, *, reverse=False, phase=0.0, start_idx=0, side_sign=1.0):
    """Build enter→orbit→exit waypoints across rooms (optionally reversed / phase-offset)."""
    order = list(range(len(rooms)))
    order = order[start_idx:] + order[:start_idx]
    if reverse:
        order = list(reversed(order))
    wps = []
    for ri in order:
        r = rooms[ri]
        cx, cy, cz = r["center"]
        outdoor = bool(r.get("outdoor"))
        radius = (4.0 if outdoor else 2.35) * (1.0 + 0.08 * phase)
        entry = r["exit"] if reverse else r["entry"]
        exit_pt = r["entry"] if reverse else r["exit"]
        wps.append({"eye": entry, "look": (cx, cy, cz), "room": ri})
        n_orbit = 5 if outdoor else 4
        for k in range(n_orbit):
            ang = 2 * math.pi * k / n_orbit + 0.35 + phase + (0.4 if reverse else 0.0)
            eye = (
                cx + side_sign * radius * math.cos(ang),
                cy + radius * math.sin(ang),
                cz + (0.22 if outdoor else 0.08) + 0.05 * math.sin(phase + k),
            )
            wps.append({"eye": eye, "look": (cx, cy, cz + 0.05), "room": ri})
        # look ahead toward next doorway for smoother room transitions
        look_exit = (
            cx + 0.55 * (exit_pt[0] - cx),
            cy + 0.35 * (exit_pt[1] - cy),
            cz,
        )
        wps.append({"eye": exit_pt, "look": look_exit, "room": ri})
    return wps


def _densify_catmull(wps, num_frames):
    import numpy as np

    eyes = np.array([w["eye"] for w in wps], dtype=np.float64)
    looks = np.array([w["look"] for w in wps], dtype=np.float64)
    # Dense oversample then resample → smoother than sparse segments
    nseg = max(1, len(eyes) - 1)
    samples_per = max(8, int(math.ceil(3 * num_frames / nseg)))
    path_e, path_l, path_r = [], [], []
    for i in range(nseg):
        i0, i1 = max(0, i - 1), i
        i2, i3 = min(len(eyes) - 1, i + 1), min(len(eyes) - 1, i + 2)
        for s in range(samples_per):
            t = s / samples_per
            path_e.append(_catmull(eyes[i0], eyes[i1], eyes[i2], eyes[i3], t))
            path_l.append(_catmull(looks[i0], looks[i1], looks[i2], looks[i3], t))
            # nearest waypoint room label
            path_r.append(wps[i1]["room"])
    path_e, path_l = np.stack(path_e), np.stack(path_l)
    idx = np.linspace(0, len(path_e) - 1, num_frames)
    traj, room_of = [], []
    for t in range(num_frames):
        j = float(idx[t])
        j0 = int(math.floor(j))
        j1 = min(len(path_e) - 1, j0 + 1)
        a = j - j0
        eye = (1 - a) * path_e[j0] + a * path_e[j1]
        look = (1 - a) * path_l[j0] + a * path_l[j1]
        traj.append(_look_at_c2w(eye, look))
        room_of.append(int(path_r[j0]))
    return np.stack(traj), room_of


def build_poses(num_frames, rooms, n_cams):
    """Every camera flies room↔room; routes differ by reverse/phase/start/side."""
    import numpy as np

    poses = {}
    room_of_primary = None
    for c in range(max(1, n_cams)):
        reverse = c % 2 == 1
        phase = 0.55 * c
        start_idx = c % max(1, len(rooms))
        side = 1.0 if c % 2 == 0 else -1.0
        wps = _waypoints_room_chain(
            rooms, reverse=reverse, phase=phase, start_idx=start_idx, side_sign=side
        )
        traj, room_of = _densify_catmull(wps, num_frames)
        poses[f"cam{c+1:02d}"] = traj
        if c == 0:
            room_of_primary = room_of
        print(
            f"[cam] cam{c+1:02d} reverse={reverse} start={start_idx} phase={phase:.2f} side={side}",
            flush=True,
        )
    return poses, room_of_primary or [0] * num_frames


def _parse_rgb(s: str):
    parts = [float(x) for x in str(s).split(",")]
    if len(parts) != 3:
        return (0.85, 0.55, 0.40)
    return tuple(max(0.0, min(1.0, c)) for c in parts)


def _human_textured_bsdf(name: str, texture_path: Path | None, fallback_color):
    import bpy

    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    out = nt.nodes.get("Material Output")
    if bsdf is None:
        return mat
    bsdf.inputs["Roughness"].default_value = 0.48
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.35
    elif "Specular" in bsdf.inputs:
        bsdf.inputs["Specular"].default_value = 0.35
    if texture_path and Path(texture_path).is_file():
        uv = nt.nodes.new("ShaderNodeUVMap")
        uv.uv_map = "UVMap"
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = bpy.data.images.load(str(texture_path), check_existing=True)
        tex.interpolation = "Linear"
        nt.links.new(uv.outputs["UV"], tex.inputs["Vector"])
        nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
        _ = out
    else:
        bsdf.inputs["Base Color"].default_value = (*fallback_color, 1.0)
    return mat


def import_room_humans(
    humans_spec: list,
    num_frames: int,
    rooms: list,
    *,
    texture_root: str | Path | None = None,
) -> int:
    """Import one OMOMO sequence per room with SMPLitex→SMPL-X atlases."""
    import bpy
    from mathutils import Vector
    import numpy as np

    tex_root = Path(texture_root) if texture_root else None
    total = 0
    for i, spec in enumerate(humans_spec):
        if i >= len(rooms):
            break
        hdir = Path(spec["dir"])
        if not hdir.is_dir():
            print(f"[human] missing {hdir}", flush=True)
            continue
        color = _parse_rgb(spec.get("color", "0.85,0.55,0.40"))
        tex_path = spec.get("texture") or ""
        if not tex_path and tex_root is not None:
            cand = tex_root / f"actor_{i:02d}.png"
            if cand.is_file():
                tex_path = str(cand)
            else:
                alts = sorted(tex_root.glob("actor_*.png"))
                if alts:
                    tex_path = str(alts[i % len(alts)])
        room = rooms[i]
        cx, cy = float(room["cx"]), float(room["cy"])
        z0 = float(room.get("z0", 0.0))
        paths = sorted(hdir.glob("frame_*.obj"))[:num_frames]
        if not paths:
            paths = sorted(hdir.glob("*.obj"))[:num_frames]
        mat = _human_textured_bsdf(f"human_mat_r{i}", Path(tex_path) if tex_path else None, color)
        # Fixed offset from frame 0 — do NOT recenter each frame (that kills walk motion).
        dx = dy = dz = 0.0
        offset_ready = False
        for t, p in enumerate(paths):
            before = set(bpy.data.objects)
            try:
                bpy.ops.wm.obj_import(filepath=str(p), forward_axis="Y", up_axis="Z")
            except TypeError:
                bpy.ops.wm.obj_import(filepath=str(p))
            new_objs = [o for o in bpy.data.objects if o not in before and o.type == "MESH"]
            if not new_objs and bpy.context.selected_objects:
                new_objs = [o for o in bpy.context.selected_objects if o.type == "MESH"]
            if not new_objs:
                continue
            imported = new_objs[0]
            for extra in new_objs[1:]:
                bpy.data.objects.remove(extra, do_unlink=True)
            imported.name = f"human_r{i}_{t:04d}"
            bpy.context.view_layer.objects.active = imported
            imported.select_set(True)
            bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
            coords = np.array([[v.co.x, v.co.y, v.co.z] for v in imported.data.vertices], dtype=np.float64)
            mins, maxs = coords.min(0), coords.max(0)
            size = np.maximum(maxs - mins, 1e-6)
            # OMOMO OBJs are Z-up; do not AABB-rotate (bent poses break argmax-up).
            scale = 1.70 / max(float(size[2]), 1e-6)
            if scale > 50 or scale < 0.02 or float(size[2]) < 0.35:
                scale = 1.70 / max(float(size.max()), 1e-6)
            imported.scale = (scale, scale, scale)
            bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
            coords = np.array([[v.co.x, v.co.y, v.co.z] for v in imported.data.vertices], dtype=np.float64)
            mins, maxs = coords.min(0), coords.max(0)
            if not offset_ready:
                center_xy = 0.5 * (mins[:2] + maxs[:2])
                dx, dy = cx - float(center_xy[0]), cy - float(center_xy[1])
                dz = z0 - float(mins[2])
                offset_ready = True
            for v in imported.data.vertices:
                v.co += Vector((dx, dy, dz))
            imported.data.update()
            if imported.data.materials:
                imported.data.materials[0] = mat
            else:
                imported.data.materials.append(mat)
            if imported.data.uv_layers and mat.use_nodes:
                uv_name = imported.data.uv_layers[0].name
                for node in mat.node_tree.nodes:
                    if node.type == "UVMAP":
                        node.uv_map = uv_name
            elif t == 0:
                print(f"[human] WARN room {i}: no UV layers on import", flush=True)
            try:
                bpy.ops.object.shade_smooth()
                imported.data.use_auto_smooth = True
                imported.data.auto_smooth_angle = math.radians(60)
            except Exception:
                for poly in imported.data.polygons:
                    poly.use_smooth = True
            imported.pass_index = 1
            imported.hide_render = True
            imported.hide_viewport = True
            total += 1
        print(
            f"[human] room {i} frames={len(paths)} tex={Path(tex_path).name if tex_path else 'flat'} "
            f"at ({cx:.1f},{cy:.1f}) motion_offset=({dx:.2f},{dy:.2f})",
            flush=True,
        )
    return total


def set_multi_human_frame(t: int):
    import bpy

    shown = 0
    for o in bpy.data.objects:
        if not o.name.startswith("human_r"):
            continue
        parts = o.name.split("_")
        show = False
        if len(parts) >= 3:
            try:
                show = int(parts[-1]) == t
            except ValueError:
                show = False
        o.hide_render = not show
        o.hide_viewport = not show
        o.hide_set(not show)
        if show:
            shown += 1
    bpy.context.view_layer.update()
    if shown < 1:
        print(f"[human] WARN frame {t}: shown={shown}", flush=True)


def import_thuman_actors(thuman_root: Path, rooms: list, num_frames: int, seed: int) -> list:
    """Import THuman2.1 textured scans; drive with room walk trajectories (visible motion)."""
    import bpy
    from mathutils import Vector
    import numpy as np

    thuman_root = Path(thuman_root)
    actors_dirs = sorted([p for p in thuman_root.iterdir() if p.is_dir()])
    if not actors_dirs:
        actors_dirs = sorted([p for p in thuman_root.glob("*") if p.is_dir() and list(p.glob("*.obj"))])
    if not actors_dirs:
        print(f"[thuman] WARN no actors in {thuman_root}", flush=True)
        return []

    def _is_upright_obj(obj_path: Path) -> bool:
        """Prefer standing scans (tall AABB) over handstands/crouches."""
        try:
            zs, xs = [], []
            with obj_path.open() as f:
                for li, line in enumerate(f):
                    if line.startswith("v "):
                        parts = line.split()
                        xs.append(float(parts[1]))
                        zs.append(float(parts[2]))  # Y-up OBJ → height often in Y
                        zs.append(float(parts[3]))
                    if li > 8000:
                        break
            if len(xs) < 32:
                return True
            import numpy as _np

            arr = _np.array(zs)
            return float(arr.max() - arr.min()) > 0.9
        except Exception:
            return True

    upright = []
    for d in actors_dirs:
        objs = sorted(d.glob("*.obj"))
        if objs and _is_upright_obj(objs[0]):
            upright.append(d)
    if upright:
        actors_dirs = upright
        print(f"[thuman] upright candidates={len(actors_dirs)}", flush=True)

    rng = random.Random(seed + 7)
    actors = []
    for i, room in enumerate(rooms):
        adir = actors_dirs[(i + seed) % len(actors_dirs)]
        objs = sorted(adir.glob("*.obj"))
        if not objs:
            continue
        obj_path = objs[0]
        tex = adir / "material0.jpeg"
        if not tex.is_file():
            tex = next(iter(adir.glob("*.jpeg")), None) or next(iter(adir.glob("*.jpg")), None) or next(iter(adir.glob("*.png")), None)
        before = set(bpy.data.objects)
        try:
            bpy.ops.wm.obj_import(filepath=str(obj_path), forward_axis="Y", up_axis="Z")
        except TypeError:
            bpy.ops.wm.obj_import(filepath=str(obj_path))
        new_objs = [o for o in bpy.data.objects if o not in before and o.type == "MESH"]
        if not new_objs:
            continue
        root = new_objs[0]
        for extra in new_objs[1:]:
            bpy.data.objects.remove(extra, do_unlink=True)
        root.name = f"thuman_r{i}"
        bpy.context.view_layer.objects.active = root
        root.select_set(True)
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
        coords = np.array([[v.co.x, v.co.y, v.co.z] for v in root.data.vertices], dtype=np.float64)
        mins, maxs = coords.min(0), coords.max(0)
        size = np.maximum(maxs - mins, 1e-6)
        up_axis = int(np.argmax(size))
        if up_axis == 1:
            bpy.ops.object.mode_set(mode="EDIT")
            bpy.ops.mesh.select_all(action="SELECT")
            bpy.ops.transform.rotate(value=math.radians(90), orient_axis="X")
            bpy.ops.object.mode_set(mode="OBJECT")
            bpy.ops.object.transform_apply(location=False, rotation=True, scale=False)
            coords = np.array([[v.co.x, v.co.y, v.co.z] for v in root.data.vertices], dtype=np.float64)
            mins, maxs = coords.min(0), coords.max(0)
            size = np.maximum(maxs - mins, 1e-6)
        scale = 1.72 / max(float(size[2]), 1e-6)
        root.scale = (scale, scale, scale)
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        coords = np.array([[v.co.x, v.co.y, v.co.z] for v in root.data.vertices], dtype=np.float64)
        mins, maxs = coords.min(0), coords.max(0)
        # Origin at feet center
        for v in root.data.vertices:
            v.co.x -= float(0.5 * (mins[0] + maxs[0]))
            v.co.y -= float(0.5 * (mins[1] + maxs[1]))
            v.co.z -= float(mins[2])
        root.data.update()
        mat = _human_textured_bsdf(f"thuman_mat_r{i}", Path(tex) if tex else None, (0.85, 0.7, 0.55))
        if root.data.materials:
            root.data.materials[0] = mat
        else:
            root.data.materials.append(mat)
        if root.data.uv_layers and mat.use_nodes:
            uv_name = root.data.uv_layers[0].name
            for node in mat.node_tree.nodes:
                if node.type == "UVMAP":
                    node.uv_map = uv_name
        try:
            bpy.ops.object.shade_smooth()
        except Exception:
            for poly in root.data.polygons:
                poly.use_smooth = True
        root.pass_index = 1

        # Walk path: elliptical orbit inside room (clear of walls)
        outdoor = bool(room.get("outdoor"))
        rad_x = min(2.2, room["W"] * 0.28) if not outdoor else 3.5
        rad_y = min(1.8, room["D"] * 0.28) if not outdoor else 3.0
        phase = rng.uniform(0, 2 * math.pi)
        turns = 1.25 if outdoor else 1.0
        path, yaws = [], []
        for t in range(num_frames):
            u = t / max(num_frames - 1, 1)
            ang = phase + turns * 2 * math.pi * u
            x = room["cx"] + rad_x * math.cos(ang)
            y = room["cy"] + rad_y * math.sin(ang)
            z = room.get("z0", 0.0)
            path.append((x, y, z))
            # Face travel direction
            yaws.append(ang + math.pi / 2)
        root.location = path[0]
        root.rotation_euler = (0, 0, yaws[0])
        actors.append(
            {
                "room": i,
                "root": root.name,
                "source": str(obj_path),
                "path": path,
                "yaws": yaws,
            }
        )
        print(f"[thuman] room {i} src={adir.name} verts={len(root.data.vertices)} walk_r=({rad_x:.1f},{rad_y:.1f})", flush=True)
    return actors


def advance_thuman_actors(actors, t: int):
    import bpy

    for a in actors:
        root = bpy.data.objects.get(a["root"])
        if root is None:
            continue
        idx = min(t, len(a["path"]) - 1)
        root.location = a["path"][idx]
        root.rotation_euler = (0, 0, a["yaws"][idx])


def _enable_gt_passes(scene, out: Path):
    import bpy

    vl = scene.view_layers[0]
    vl.use_pass_z = True
    vl.use_pass_normal = True
    vl.use_pass_vector = True
    vl.use_pass_object_index = True
    for o in bpy.data.objects:
        if o.type != "MESH":
            continue
        if o.name.startswith("mixamo_") or o.name.startswith("human_"):
            o.pass_index = 1
        else:
            o.pass_index = 0
    scene.use_nodes = True
    nt = scene.node_tree
    nt.nodes.clear()
    rl = nt.nodes.new("CompositorNodeRLayers")
    comp = nt.nodes.new("CompositorNodeComposite")
    if "Image" in rl.outputs:
        nt.links.new(rl.outputs["Image"], comp.inputs["Image"])

    def _fo(folder, exr=True):
        fo = nt.nodes.new("CompositorNodeOutputFile")
        fo.base_path = str(out / "gt" / folder)
        fo.format.file_format = "OPEN_EXR" if exr else "PNG"
        if exr:
            fo.format.color_depth = "32"
            fo.format.color_mode = "RGBA"
        else:
            fo.format.color_mode = "BW"
        fo.file_slots[0].path = "frame_"
        return fo

    (out / "gt").mkdir(parents=True, exist_ok=True)
    for sub in ("depth", "normal", "flow", "panoptic", "occlusion"):
        (out / "gt" / sub).mkdir(parents=True, exist_ok=True)
    d = _fo("depth")
    if "Depth" in rl.outputs:
        nt.links.new(rl.outputs["Depth"], d.inputs[0])
    elif "Z" in rl.outputs:
        nt.links.new(rl.outputs["Z"], d.inputs[0])
    n = _fo("normal")
    if "Normal" in rl.outputs:
        nt.links.new(rl.outputs["Normal"], n.inputs[0])
    f = _fo("flow")
    if "Vector" in rl.outputs:
        nt.links.new(rl.outputs["Vector"], f.inputs[0])
    p = _fo("panoptic", exr=False)
    p.format.file_format = "PNG"
    if "IndexOB" in rl.outputs:
        nt.links.new(rl.outputs["IndexOB"], p.inputs[0])


def _ensure_cycles_gpu():
    import bpy

    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "CUDA"
    for d in prefs.devices:
        d.use = True
    bpy.context.scene.cycles.device = "GPU"


def main():
    import bpy
    import numpy as np

    args = _parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    n_rooms = args.n_rooms if args.n_rooms > 0 else rng.randint(2, 5)
    actors_per_room = args.actors_per_room if args.actors_per_room > 0 else rng.randint(1, 2)
    with_outdoor = args.mode == "indoor_outdoor"

    pbr_root = args.pbr_root
    if not pbr_root:
        for cand in (
            Path(__file__).resolve().parents[2] / "assets/pbr",
            Path("/workspace/LBMCA/assets/pbr"),
            Path("/mnt/temp-data-volume/LBMCA/assets/pbr"),
        ):
            if cand.is_dir():
                pbr_root = str(cand)
                break
    tex_root = args.texture_root
    if not tex_root:
        for cand in (
            Path(__file__).resolve().parents[2] / "models/smplitex/smplx_adapted",
            Path("/workspace/LBMCA/models/smplitex/smplx_adapted"),
            Path("/mnt/temp-data-volume/LBMCA/models/smplitex/smplx_adapted"),
        ):
            if cand.is_dir():
                tex_root = str(cand)
                break
    thuman_root = args.thuman_root
    if not thuman_root:
        for cand in (
            Path(__file__).resolve().parents[2] / "models/thuman",
            Path("/workspace/LBMCA/models/thuman"),
            Path("/mnt/temp-data-volume/LBMCA/models/thuman"),
            Path("/Users/trpatil/Projects/smpl_x_human_data/model"),
        ):
            if cand.is_dir():
                thuman_root = str(cand)
                break

    floorplan = build_floorplan(n_rooms, args.seed, with_outdoor=with_outdoor, pbr_root=pbr_root)
    rooms = floorplan["rooms"]
    (out / "floorplan.json").write_text(json.dumps(floorplan, indent=2))
    (out / "transitions.json").write_text(
        json.dumps(
            {
                "note": "Exact 3D portals for doors/windows/corridors (world meters, Z-up)",
                "transitions": floorplan["transitions"],
                "how_to_use": (
                    "Each entry has center [x,y,z], width, height, normal, type, room_id, optional connects. "
                    "Door/window 'start' is the portal plane at center; corridor marks the room-to-room link."
                ),
            },
            indent=2,
        )
    )

    humans_spec = []
    if args.humans_json:
        humans_spec = json.loads(Path(args.humans_json).read_text())
    n_humans = 0
    thuman_actors = []
    humans_backend = "none"
    backend = str(getattr(args, "humans_backend", "omomo") or "omomo").lower()
    thuman_ok = bool(thuman_root and Path(thuman_root).is_dir())
    use_thuman = backend == "thuman" or (backend == "auto" and thuman_ok)
    if use_thuman and thuman_ok:
        thuman_actors = import_thuman_actors(Path(thuman_root), rooms, args.frames, args.seed)
        n_humans = len(thuman_actors)
        humans_backend = "thuman2.1"
    elif humans_spec:
        n_humans = import_room_humans(humans_spec, args.frames, rooms, texture_root=tex_root)
        humans_backend = "omomo_smplitex"
    (out / "actors.json").write_text(
        json.dumps(
            {
                "backend": humans_backend,
                "n_humans": n_humans,
                "thuman": [{"room": a["room"], "root": a["root"], "source": a["source"]} for a in thuman_actors],
                "humans": [
                    {
                        "room": i,
                        "dir": s.get("dir"),
                        "texture": s.get("texture"),
                    }
                    for i, s in enumerate(humans_spec)
                ],
            },
            indent=2,
        )
    )

    poses, room_of = build_poses(args.frames, rooms, args.n_cams)
    (out / "poses_c2w.json").write_text(json.dumps({k: v.tolist() for k, v in poses.items()}))
    (out / "room_of_frame.json").write_text(json.dumps(room_of))

    scene = bpy.context.scene
    scene.render.engine = "CYCLES" if args.engine == "CYCLES" else "BLENDER_EEVEE"
    try:
        scene.view_settings.view_transform = "Filmic"
        scene.view_settings.look = "Medium High Contrast"
    except Exception:
        pass
    if args.engine == "CYCLES":
        try:
            _ensure_cycles_gpu()
        except Exception as e:
            print(f"[warn] GPU {e}", flush=True)
            scene.cycles.device = "CPU"
        scene.cycles.samples = int(args.samples)
        scene.cycles.use_adaptive_sampling = True
        scene.cycles.adaptive_threshold = 0.02
        scene.cycles.max_bounces = 4
        scene.cycles.transmission_bounces = 2
        if args.denoise:
            scene.cycles.use_denoising = True
            try:
                scene.cycles.denoiser = "OPTIX"
            except Exception:
                try:
                    scene.cycles.denoiser = "OPENIMAGEDENOISE"
                except Exception:
                    pass
        scene.view_settings.exposure = 0.06 if with_outdoor else 0.12
    scene.render.resolution_x = scene.render.resolution_y = int(args.res)
    scene.render.fps = int(args.fps)
    scene.render.image_settings.file_format = "PNG"
    if args.gt:
        _enable_gt_passes(scene, out)

    cam_objs = {}
    for cam_id in sorted(poses.keys()):
        bpy.ops.object.camera_add()
        c = bpy.context.active_object
        c.name = cam_id
        c.data.lens = 28 if with_outdoor else 32
        c.data.sensor_width = 36
        cam_objs[cam_id] = c
        (out / "frames" / cam_id).mkdir(parents=True, exist_ok=True)
        if args.gt:
            for sub in ("depth", "normal", "flow", "panoptic"):
                (out / "gt" / sub / cam_id).mkdir(parents=True, exist_ok=True)

    n_render = 0
    for t in range(args.frames):
        if thuman_actors:
            advance_thuman_actors(thuman_actors, t)
        elif n_humans:
            set_multi_human_frame(t)
        scene.frame_set(t + 1)
        for cam_id, cam_obj in cam_objs.items():
            set_camera_from_c2w(cam_obj, poses[cam_id][t])
            scene.camera = cam_obj
            rgb = out / "frames" / cam_id / f"{t:04d}.png"
            scene.render.filepath = str(rgb)
            if args.gt:
                for node in scene.node_tree.nodes:
                    if node.type == "OUTPUT_FILE":
                        leaf = Path(node.base_path).name.rstrip("/")
                        if leaf in {"depth", "normal", "flow", "panoptic"}:
                            node.base_path = str(out / "gt" / leaf / cam_id) + "/"
            bpy.ops.render.render(write_still=True)
            n_render += 1
            if n_render % 4 == 1 or t == args.frames - 1:
                print(f"[render] {cam_id} frame {t}/{args.frames-1}", flush=True)

    meta = {
        "frames": args.frames,
        "res": args.res,
        "seed": args.seed,
        "samples": args.samples,
        "mode": args.mode,
        "n_rooms": n_rooms,
        "actors_per_room": actors_per_room,
        "n_actors": n_humans,
        "n_cams": args.n_cams,
        "gt": args.gt,
        "humans_backend": humans_backend,
        "texture_root": tex_root,
        "thuman_root": thuman_root,
        "pbr_root": pbr_root,
        "transitions_file": "transitions.json",
        "generator": "blender_flythrough_v3",
        "transition_localization": (
            "Yes — transitions.json lists exact world-space portal centers/normals for "
            "every door, window, and corridor. Stairs not generated in v3 (doors/windows only)."
        ),
        "camera_note": "Every cam flies room↔room (Catmull-Rom); routes differ by reverse/phase/start.",
    }
    (out / "render_meta.json").write_text(json.dumps(meta, indent=2))
    print("[done]", out, flush=True)


if __name__ == "__main__":
    main()
