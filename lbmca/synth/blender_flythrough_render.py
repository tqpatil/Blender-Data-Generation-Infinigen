"""Blender flythrough: connected multi-room + indoor→outdoor with per-room OMOMO.

  blender -b -P blender_flythrough_render.py -- \\
    --out /path --mode connected_rooms --frames 48 --res 720 --samples 192 \\
    --seed 300 --n-rooms 4 --humans-json /path/humans.json

humans.json: [{"dir": ".../room0", "xy": [cx,cy], "color": "0.9,0.5,0.3"}, ...]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    if argv is None:
        argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--mode",
        default="connected_rooms",
        choices=["connected_rooms", "indoor_outdoor"],
    )
    ap.add_argument("--frames", type=int, default=48)
    ap.add_argument("--res", type=int, default=720)
    ap.add_argument("--seed", type=int, default=300)
    ap.add_argument("--samples", type=int, default=192)
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--n-rooms", type=int, default=4)
    ap.add_argument("--humans-json", default="", help="JSON list of {dir,xy,color,texture}")
    ap.add_argument("--n-cams", type=int, default=3, help="1 path + N-1 exo")
    ap.add_argument("--engine", default="CYCLES", choices=["CYCLES", "EEVEE"])
    ap.add_argument("--denoise", action="store_true", default=True)
    ap.add_argument("--no-denoise", action="store_false", dest="denoise")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--gt", action="store_true")
    ap.add_argument(
        "--pbr-root",
        default="",
        help="Root with wood/plaster/tiles/grass/concrete + outdoor_hdri.exr",
    )
    ap.add_argument(
        "--texture-root",
        default="",
        help="Folder of actor_XX.png SMPL-X atlases (SMPLitex-adapted)",
    )
    return ap.parse_args(argv)


def _find_map(folder: Path, *needles: str) -> Path | None:
    if not folder or not Path(folder).is_dir():
        return None
    files = list(Path(folder).glob("*"))
    for n in needles:
        for f in files:
            if n.lower() in f.name.lower() and f.suffix.lower() in {".jpg", ".jpeg", ".png", ".exr", ".hdr"}:
                return f
    return None


def _noise_bsdf(name, color, roughness=0.5, metallic=0.0, scale=4.0, contrast=0.08, wood_grain=False):
    import bpy

    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    tex = nt.nodes.new("ShaderNodeTexNoise")
    tex.inputs["Scale"].default_value = scale
    tex.inputs["Detail"].default_value = 8.0 if wood_grain else 4.0
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.5 - contrast
    ramp.color_ramp.elements[0].color = (color[0] * 0.7, color[1] * 0.7, color[2] * 0.7, 1)
    ramp.color_ramp.elements[1].position = 0.5 + contrast
    ramp.color_ramp.elements[1].color = (min(1, color[0] * 1.15), min(1, color[1] * 1.15), min(1, color[2] * 1.15), 1)
    nt.links.new(tex.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = roughness
    if "Metallic" in bsdf.inputs:
        bsdf.inputs["Metallic"].default_value = metallic
    nt.links.new(bsdf.outputs[0], out.inputs[0])
    return mat


def _pbr_bsdf(
    name: str,
    folder: Path | None,
    *,
    scale: float = 2.0,
    fallback_color=(0.7, 0.7, 0.7),
    fallback_rough=0.6,
    metallic: float = 0.0,
):
    """Image-based PBR material; falls back to procedural noise if maps missing."""
    import bpy

    color_p = _find_map(folder, "_Color", "Color", "albedo", "diff") if folder else None
    if color_p is None:
        return _noise_bsdf(name, fallback_color, fallback_rough, metallic=metallic, scale=6.0, contrast=0.1)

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

    def _img(path: Path, non_color: bool = False):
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
    if rough_p is not None:
        rn = _img(rough_p, non_color=True)
        nt.links.new(rn.outputs["Color"], bsdf.inputs["Roughness"])
    else:
        bsdf.inputs["Roughness"].default_value = fallback_rough
    nrm_p = _find_map(folder, "NormalGL", "Normal", "nor")
    if nrm_p is not None and "Normal" in bsdf.inputs:
        nn = _img(nrm_p, non_color=True)
        nmap = nt.nodes.new("ShaderNodeNormalMap")
        nt.links.new(nn.outputs["Color"], nmap.inputs["Color"])
        nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])
    ao_p = _find_map(folder, "AmbientOcclusion", "AO", "ao")
    if ao_p is not None:
        ao = _img(ao_p, non_color=True)
        mix = nt.nodes.new("ShaderNodeMixRGB")
        mix.blend_type = "MULTIPLY"
        mix.inputs["Fac"].default_value = 0.55
        nt.links.new(col.outputs["Color"], mix.inputs["Color1"])
        nt.links.new(ao.outputs["Color"], mix.inputs["Color2"])
        nt.links.new(mix.outputs["Color"], bsdf.inputs["Base Color"])
    if "Metallic" in bsdf.inputs:
        bsdf.inputs["Metallic"].default_value = metallic
    nt.links.new(bsdf.outputs[0], out.inputs[0])
    return mat


def _glass_bsdf(name: str, ior: float = 1.45):
    """Cheap window glass: Principled + alpha (avoids heavy Glass BSDF caustics)."""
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
        bsdf.inputs["Transmission Weight"].default_value = 0.85
    elif "Transmission" in bsdf.inputs:
        bsdf.inputs["Transmission"].default_value = 0.85
    if "IOR" in bsdf.inputs:
        bsdf.inputs["IOR"].default_value = ior
    if "Alpha" in bsdf.inputs:
        bsdf.inputs["Alpha"].default_value = 0.35
    nt.links.new(bsdf.outputs[0], out.inputs[0])
    mat.blend_method = "BLEND"
    try:
        mat.shadow_method = "NONE"
    except Exception:
        pass
    return mat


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
        # Atlas PNGs already authored with image-space V (v=0 at top via 1-v bake).
        nt.links.new(uv.outputs["UV"], tex.inputs["Vector"])
        nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
        _ = out
    else:
        bsdf.inputs["Base Color"].default_value = (*fallback_color, 1.0)
    return mat


def _add_doorway(name_prefix, x, y, z_mid, *, wall_mat, wood_mat, facing_x=True, half_w=0.55, door_h=2.1, open_angle=0.0):
    """Real door frame + panel (optionally ajar) instead of a bare wall gap."""
    import bpy
    import mathutils

    frame_t = 0.06
    # Threshold
    if facing_x:
        _box(f"{name_prefix}_sill", (x, y, 0.04), (0.12, half_w + 0.08, 0.04), wood_mat)
        # jambs
        _box(f"{name_prefix}_jamb_l", (x, y - half_w - frame_t, door_h / 2), (0.08, frame_t, door_h / 2), wood_mat)
        _box(f"{name_prefix}_jamb_r", (x, y + half_w + frame_t, door_h / 2), (0.08, frame_t, door_h / 2), wood_mat)
        _box(f"{name_prefix}_header", (x, y, door_h + frame_t), (0.08, half_w + 2 * frame_t, frame_t), wood_mat)
        # Door panel hinged on left jamb
        bpy.ops.mesh.primitive_cube_add(location=(x + 0.02, y - half_w + 0.02, door_h / 2 - 0.02))
        door = bpy.context.active_object
        door.name = f"{name_prefix}_panel"
        door.scale = (0.03, half_w - 0.02, door_h / 2 - 0.04)
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        # pivot at hinge
        for v in door.data.vertices:
            v.co.y += half_w - 0.02
        door.location = (x + 0.02, y - half_w, door_h / 2 - 0.02)
        door.rotation_euler = (0, 0, open_angle)
        if door.data.materials:
            door.data.materials[0] = wood_mat
        else:
            door.data.materials.append(wood_mat)
    else:
        _box(f"{name_prefix}_sill", (x, y, 0.04), (half_w + 0.08, 0.12, 0.04), wood_mat)
        _box(f"{name_prefix}_jamb_l", (x - half_w - frame_t, y, door_h / 2), (frame_t, 0.08, door_h / 2), wood_mat)
        _box(f"{name_prefix}_jamb_r", (x + half_w + frame_t, y, door_h / 2), (frame_t, 0.08, door_h / 2), wood_mat)
        _box(f"{name_prefix}_header", (x, y, door_h + frame_t), (half_w + 2 * frame_t, 0.08, frame_t), wood_mat)
        bpy.ops.mesh.primitive_cube_add(location=(x - half_w + 0.02, y + 0.02, door_h / 2 - 0.02))
        door = bpy.context.active_object
        door.name = f"{name_prefix}_panel"
        door.scale = (half_w - 0.02, 0.03, door_h / 2 - 0.04)
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        for v in door.data.vertices:
            v.co.x += half_w - 0.02
        door.location = (x - half_w, y + 0.02, door_h / 2 - 0.02)
        door.rotation_euler = (0, 0, open_angle)
        if door.data.materials:
            door.data.materials[0] = wood_mat
        else:
            door.data.materials.append(wood_mat)
    _ = (wall_mat, mathutils, z_mid)
    return door


def _add_window(name, cx, cy, cz, *, wall_mat, glass_mat, wood_mat, width=1.6, height=1.15, facing_y=True):
    import bpy

    frame_t = 0.05
    depth = 0.08
    if facing_y:
        # opening already assumed in wall; add frame + glass plane
        _box(f"{name}_sill", (cx, cy, cz - height / 2 - frame_t), (width / 2 + frame_t, depth, frame_t), wood_mat)
        _box(f"{name}_header", (cx, cy, cz + height / 2 + frame_t), (width / 2 + frame_t, depth, frame_t), wood_mat)
        _box(f"{name}_jl", (cx - width / 2 - frame_t, cy, cz), (frame_t, depth, height / 2), wood_mat)
        _box(f"{name}_jr", (cx + width / 2 + frame_t, cy, cz), (frame_t, depth, height / 2), wood_mat)
        # mullion
        _box(f"{name}_mull", (cx, cy, cz), (0.03, depth * 0.8, height / 2 - 0.02), wood_mat)
        bpy.ops.mesh.primitive_plane_add(size=1.0, location=(cx, cy, cz))
        glass = bpy.context.active_object
        glass.name = f"{name}_glass"
        glass.scale = (width / 2 - 0.02, height / 2 - 0.02, 1)
        glass.rotation_euler = (math.radians(90), 0, 0)
        bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
        glass.data.materials.append(glass_mat)
    else:
        _box(f"{name}_sill", (cx, cy, cz - height / 2 - frame_t), (depth, width / 2 + frame_t, frame_t), wood_mat)
        _box(f"{name}_header", (cx, cy, cz + height / 2 + frame_t), (depth, width / 2 + frame_t, frame_t), wood_mat)
        _box(f"{name}_jl", (cx, cy - width / 2 - frame_t, cz), (depth, frame_t, height / 2), wood_mat)
        _box(f"{name}_jr", (cx, cy + width / 2 + frame_t, cz), (depth, frame_t, height / 2), wood_mat)
        bpy.ops.mesh.primitive_plane_add(size=1.0, location=(cx, cy, cz))
        glass = bpy.context.active_object
        glass.name = f"{name}_glass"
        glass.scale = (height / 2 - 0.02, width / 2 - 0.02, 1)
        glass.rotation_euler = (0, math.radians(90), 0)
        bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
        glass.data.materials.append(glass_mat)
    _ = wall_mat
    return glass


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


def _look_at_c2w(eye, target, up=None):
    import numpy as np

    eye = np.asarray(eye, dtype=np.float64).reshape(3)
    target = np.asarray(target, dtype=np.float64).reshape(3)
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64) if up is None else np.asarray(up, dtype=np.float64)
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
    c2w = np.eye(4, dtype=np.float64)
    c2w[:3, :3] = np.stack([right, down, forward], axis=1)
    c2w[:3, 3] = eye
    return c2w


def set_camera_from_c2w(cam_obj, c2w):
    import mathutils
    import numpy as np

    R = c2w[:3, :3]
    t = c2w[:3, 3]
    right, down, forward = R[:, 0], R[:, 1], R[:, 2]
    up = -down
    Rb = np.stack([right, up, -forward], axis=1)
    M = np.eye(4)
    M[:3, :3] = Rb
    M[:3, 3] = t
    cam_obj.matrix_world = mathutils.Matrix(M.tolist())


ROOM_STYLES = (
    {
        "name": "living",
        "wall": (0.86, 0.82, 0.74),
        "floor": (0.42, 0.28, 0.14),
        "accent": (0.18, 0.28, 0.48),
        "furniture": "sofa",
    },
    {
        "name": "kitchen",
        "wall": (0.92, 0.92, 0.90),
        "floor": (0.55, 0.55, 0.52),
        "accent": (0.72, 0.72, 0.74),
        "furniture": "counter",
    },
    {
        "name": "bedroom",
        "wall": (0.78, 0.82, 0.88),
        "floor": (0.48, 0.34, 0.20),
        "accent": (0.55, 0.35, 0.45),
        "furniture": "bed",
    },
    {
        "name": "dining",
        "wall": (0.90, 0.86, 0.78),
        "floor": (0.38, 0.24, 0.12),
        "accent": (0.35, 0.22, 0.12),
        "furniture": "table",
    },
    {
        "name": "office",
        "wall": (0.82, 0.84, 0.80),
        "floor": (0.30, 0.30, 0.32),
        "accent": (0.20, 0.35, 0.30),
        "furniture": "desk",
    },
    {
        "name": "studio",
        "wall": (0.95, 0.93, 0.90),
        "floor": (0.70, 0.68, 0.64),
        "accent": (0.90, 0.55, 0.20),
        "furniture": "easel",
    },
)


def _furnish(style: dict, ox: float, oy: float, W: float, D: float, H: float, seed: int):
    import random

    rng = random.Random(seed)
    wood = _noise_bsdf(f"wood_{seed}", (0.38, 0.24, 0.12), 0.4, scale=10, contrast=0.1, wood_grain=True)
    fabric = _noise_bsdf(f"fab_{seed}", style["accent"], 0.85, scale=6, contrast=0.08)
    metal = _noise_bsdf(f"met_{seed}", (0.72, 0.72, 0.74), 0.22, metallic=0.85, scale=3)
    kind = style["furniture"]
    cx, cy = ox + W * 0.5, oy + D * 0.5
    # Keep center clear for human (~2.2m radius).
    if kind == "sofa":
        _box(f"sofa_{seed}", (ox + W * 0.22, oy + D * 0.78, 0.35), (1.1, 0.4, 0.35), fabric)
        _box(f"shelf_{seed}", (ox + W * 0.88, oy + D * 0.70, 1.0), (0.22, 0.5, 1.0), wood)
    elif kind == "counter":
        _box(f"counter_{seed}", (ox + W * 0.15, oy + D * 0.5, 0.45), (0.35, D * 0.35, 0.45), wood)
        _box(f"fridge_{seed}", (ox + W * 0.85, oy + D * 0.2, 0.95), (0.35, 0.35, 0.95), metal)
    elif kind == "bed":
        _box(f"bed_{seed}", (ox + W * 0.72, oy + D * 0.55, 0.28), (1.0, 1.6, 0.28), fabric)
        _box(f"night_{seed}", (ox + W * 0.72, oy + D * 0.18, 0.3), (0.25, 0.25, 0.3), wood)
    elif kind == "table":
        _box(f"table_{seed}", (ox + W * 0.7, oy + D * 0.35, 0.4), (0.85, 0.55, 0.05), wood)
        for i, (dx, dy) in enumerate([(-0.5, -0.35), (0.5, -0.35), (-0.5, 0.35), (0.5, 0.35)]):
            _box(f"chair_{seed}_{i}", (ox + W * 0.7 + dx, oy + D * 0.35 + dy, 0.25), (0.22, 0.22, 0.25), fabric)
    elif kind == "desk":
        _box(f"desk_{seed}", (ox + W * 0.78, oy + D * 0.45, 0.4), (0.7, 0.4, 0.05), wood)
        _box(f"chairdesk_{seed}", (ox + W * 0.78, oy + D * 0.7, 0.25), (0.25, 0.25, 0.25), fabric)
        _box(f"bookcase_{seed}", (ox + W * 0.2, oy + D * 0.8, 1.1), (0.25, 0.7, 1.1), wood)
    else:
        _box(f"easel_{seed}", (ox + W * 0.8, oy + D * 0.3, 0.9), (0.08, 0.4, 0.9), wood)
        _box(f"crate_{seed}", (ox + W * 0.2, oy + D * 0.75, 0.25), (0.35, 0.35, 0.25), wood)

    for i in range(4):
        x = rng.uniform(ox + 0.6, ox + W - 0.6)
        y = rng.uniform(oy + 0.6, oy + D - 0.6)
        if (x - cx) ** 2 + (y - cy) ** 2 < 2.4**2:
            continue
        _box(
            f"prop_{seed}_{i}",
            (x, y, 0.12),
            (rng.uniform(0.12, 0.28), rng.uniform(0.12, 0.28), rng.uniform(0.08, 0.2)),
            wood if i % 2 == 0 else fabric,
        )


def build_connected_floorplan(
    n_rooms: int,
    seed: int,
    *,
    with_outdoor: bool = False,
    pbr_root: str | Path | None = None,
):
    """Chain of diverse rooms with real door/window geometry + PBR materials."""
    import bpy
    import random

    rng = random.Random(seed)
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()

    pbr = Path(pbr_root) if pbr_root else None
    wood_dir = pbr / "wood" if pbr else None
    plaster_dir = pbr / "plaster" if pbr else None
    tiles_dir = pbr / "tiles" if pbr else None
    grass_dir = pbr / "grass" if pbr else None
    concrete_dir = pbr / "concrete" if pbr else None
    wood_mat = _pbr_bsdf("pbr_wood", wood_dir, scale=3.5, fallback_color=(0.38, 0.24, 0.12), fallback_rough=0.4)
    plaster_mat = _pbr_bsdf(
        "pbr_plaster", plaster_dir, scale=2.2, fallback_color=(0.88, 0.86, 0.82), fallback_rough=0.85
    )
    tiles_mat = _pbr_bsdf("pbr_tiles", tiles_dir, scale=4.0, fallback_color=(0.55, 0.55, 0.52), fallback_rough=0.35)
    glass_mat = _glass_bsdf("pbr_glass")

    H = 3.1
    t = 0.08
    rooms = []
    x_cursor = 0.0
    corridor_w = 1.8
    door_half = 0.52
    door_clear_h = 2.15

    for i in range(n_rooms):
        style = ROOM_STYLES[(seed + i) % len(ROOM_STYLES)]
        W = rng.uniform(7.5, 10.5)
        D = rng.uniform(7.0, 9.5)
        y0 = rng.uniform(0.0, 1.8)
        ox, oy = x_cursor, y0
        # Tint plaster slightly per room via mix with style color through noise fallback name
        wall = plaster_mat if i % 2 == 0 else _pbr_bsdf(
            f"wall_{i}", plaster_dir, scale=2.0 + 0.3 * (i % 3), fallback_color=style["wall"], fallback_rough=0.88
        )
        floor = wood_mat if style["furniture"] != "kitchen" else tiles_mat
        if style["furniture"] == "office":
            floor = _pbr_bsdf(
                f"floor_conc_{i}", concrete_dir, scale=2.5, fallback_color=(0.32, 0.32, 0.34), fallback_rough=0.55
            )
        _box(f"floor_{i}", (ox + W / 2, oy + D / 2, -0.05), (W / 2, D / 2, 0.05), floor)
        _box(f"ceil_{i}", (ox + W / 2, oy + D / 2, H + 0.05), (W / 2, D / 2, 0.05), wall)

        # South wall full; North wall with window opening
        _box(f"wall_s_{i}", (ox + W / 2, oy - t, H / 2), (W / 2, t, H / 2), wall)
        win_w, win_h, win_z = 1.7, 1.2, H * 0.55
        # North wall split around window
        mid_x = ox + W * 0.55
        left_span = (mid_x - win_w / 2) - ox
        right_span = (ox + W) - (mid_x + win_w / 2)
        if left_span > 0.25:
            _box(
                f"wall_n_l_{i}",
                (ox + left_span / 2, oy + D + t, H / 2),
                (left_span / 2, t, H / 2),
                wall,
            )
        if right_span > 0.25:
            _box(
                f"wall_n_r_{i}",
                (mid_x + win_w / 2 + right_span / 2, oy + D + t, H / 2),
                (right_span / 2, t, H / 2),
                wall,
            )
        # sill / header wall bands for window hole
        _box(
            f"wall_n_sill_{i}",
            (mid_x, oy + D + t, (win_z - win_h / 2) / 2),
            (win_w / 2 + 0.05, t, max(0.05, (win_z - win_h / 2) / 2)),
            wall,
        )
        top_h = H - (win_z + win_h / 2)
        _box(
            f"wall_n_hdr_{i}",
            (mid_x, oy + D + t, win_z + win_h / 2 + top_h / 2),
            (win_w / 2 + 0.05, t, max(0.05, top_h / 2)),
            wall,
        )
        _add_window(
            f"window_{i}",
            mid_x,
            oy + D + t,
            win_z,
            wall_mat=wall,
            glass_mat=glass_mat,
            wood_mat=wood_mat,
            width=win_w,
            height=win_h,
            facing_y=True,
        )
        # Soft daylight through window
        bpy.ops.object.light_add(type="AREA", location=(mid_x, oy + D + 0.35, win_z))
        win_lit = bpy.context.active_object
        win_lit.data.energy = 900
        win_lit.data.size = 1.6
        win_lit.data.color = (1.0, 0.96, 0.88)
        win_lit.rotation_euler = (math.radians(90), 0, 0)

        mid = oy + D / 2
        if i == 0:
            _box(f"wall_w_{i}", (ox - t, oy + D / 2, H / 2), (t, D / 2, H / 2), wall)
            entry = (ox + 1.2, mid, 1.45)
        else:
            span = D / 2 - door_half - 0.08
            if span > 0.3:
                _box(
                    f"wall_w_a_{i}",
                    (ox - t, mid - door_half - span / 2 - 0.05, H / 2),
                    (t, span / 2, H / 2),
                    wall,
                )
                _box(
                    f"wall_w_b_{i}",
                    (ox - t, mid + door_half + span / 2 + 0.05, H / 2),
                    (t, span / 2, H / 2),
                    wall,
                )
            # wall above door
            above = H - door_clear_h
            _box(
                f"wall_w_above_{i}",
                (ox - t, mid, door_clear_h + above / 2),
                (t, door_half + 0.1, above / 2),
                wall,
            )
            _add_doorway(
                f"door_w_{i}",
                ox - t,
                mid,
                door_clear_h / 2,
                wall_mat=wall,
                wood_mat=wood_mat,
                facing_x=True,
                half_w=door_half,
                door_h=door_clear_h,
                open_angle=math.radians(75),
            )
            entry = (ox + 0.9, mid, 1.45)

        # East exit doorway
        span = D / 2 - door_half - 0.08
        if span > 0.3:
            _box(
                f"wall_e_a_{i}",
                (ox + W + t, mid - door_half - span / 2 - 0.05, H / 2),
                (t, span / 2, H / 2),
                wall,
            )
            _box(
                f"wall_e_b_{i}",
                (ox + W + t, mid + door_half + span / 2 + 0.05, H / 2),
                (t, span / 2, H / 2),
                wall,
            )
        above = H - door_clear_h
        _box(
            f"wall_e_above_{i}",
            (ox + W + t, mid, door_clear_h + above / 2),
            (t, door_half + 0.1, above / 2),
            wall,
        )
        _add_doorway(
            f"door_e_{i}",
            ox + W + t,
            mid,
            door_clear_h / 2,
            wall_mat=wall,
            wood_mat=wood_mat,
            facing_x=True,
            half_w=door_half,
            door_h=door_clear_h,
            open_angle=math.radians(-80),
        )
        exit_pt = (ox + W - 0.9, mid, 1.45)

        # Short corridor connector to next room
        if i < n_rooms - 1 or with_outdoor:
            corr_x0 = ox + W + 2 * t
            corr_len = corridor_w - 2 * t
            _box(
                f"corr_floor_{i}",
                (corr_x0 + corr_len / 2, mid, -0.05),
                (corr_len / 2, door_half + 0.25, 0.05),
                floor,
            )
            _box(
                f"corr_ceil_{i}",
                (corr_x0 + corr_len / 2, mid, H + 0.05),
                (corr_len / 2, door_half + 0.25, 0.05),
                wall,
            )
            _box(
                f"corr_s_{i}",
                (corr_x0 + corr_len / 2, mid - door_half - 0.2, H / 2),
                (corr_len / 2, t, H / 2),
                wall,
            )
            _box(
                f"corr_n_{i}",
                (corr_x0 + corr_len / 2, mid + door_half + 0.2, H / 2),
                (corr_len / 2, t, H / 2),
                wall,
            )

        _furnish(style, ox, oy, W, D, H, seed + i * 17)

        bpy.ops.object.light_add(type="AREA", location=(ox + W / 2, oy + D / 2, H - 0.12))
        lit = bpy.context.active_object
        lit.data.energy = 420 + 50 * (i % 3)
        lit.data.size = 3.2
        lit.data.color = (1.0, 0.98, 0.94)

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
                "center": (ox + W / 2, oy + D / 2, 1.35),
            }
        )
        x_cursor = ox + W + corridor_w

    if with_outdoor:
        last = rooms[-1]
        ox = last["ox"] + last["W"] + 0.5
        oy = max(0.0, last["oy"] - 2.0)
        W, D = 18.0, 16.0
        ground = _pbr_bsdf(
            "outdoor_ground", grass_dir, scale=8.0, fallback_color=(0.28, 0.38, 0.18), fallback_rough=0.92
        )
        _box("yard_ground", (ox + W / 2, oy + D / 2, -0.08), (W / 2, D / 2, 0.08), ground)
        path = _pbr_bsdf(
            "yard_path", concrete_dir, scale=3.0, fallback_color=(0.45, 0.45, 0.42), fallback_rough=0.7
        )
        _box("yard_path", (ox + 4.0, last["cy"], 0.01), (4.0, 0.7, 0.03), path)
        bark = _noise_bsdf("bark", (0.25, 0.16, 0.08), 0.85, scale=5)
        leaf = _noise_bsdf("leaf", (0.18, 0.42, 0.16), 0.9, scale=8)
        rock = _pbr_bsdf(
            "rock", concrete_dir, scale=1.5, fallback_color=(0.45, 0.45, 0.42), fallback_rough=0.75
        )
        for k in range(7):
            tx = ox + 2.5 + (k % 4) * 3.5 + rng.uniform(-0.4, 0.4)
            ty = oy + 2.0 + (k // 4) * 5.0 + rng.uniform(-0.5, 0.5)
            bpy.ops.mesh.primitive_cylinder_add(radius=0.18, depth=2.2, location=(tx, ty, 1.1))
            tr = bpy.context.active_object
            tr.name = f"tree_trunk_{k}"
            tr.data.materials.append(bark)
            bpy.ops.mesh.primitive_ico_sphere_add(radius=1.1, location=(tx, ty, 2.6))
            canopy = bpy.context.active_object
            canopy.name = f"tree_canopy_{k}"
            canopy.data.materials.append(leaf)
        for k in range(5):
            _box(
                f"rock_{k}",
                (ox + rng.uniform(3, W - 3), oy + rng.uniform(3, D - 3), 0.2),
                (rng.uniform(0.3, 0.7), rng.uniform(0.3, 0.7), rng.uniform(0.15, 0.35)),
                rock,
            )
        # HDRI world + sun
        world = bpy.data.worlds.new("OutdoorWorld")
        bpy.context.scene.world = world
        world.use_nodes = True
        wn, wl = world.node_tree.nodes, world.node_tree.links
        wn.clear()
        wout = wn.new("ShaderNodeOutputWorld")
        bg = wn.new("ShaderNodeBackground")
        hdri = None
        if pbr is not None:
            for cand in ("outdoor_hdri.exr", "outdoor_hdri.hdr"):
                cp = pbr / cand
                if cp.is_file():
                    hdri = cp
                    break
        if hdri is not None:
            env = wn.new("ShaderNodeTexEnvironment")
            env.image = bpy.data.images.load(str(hdri), check_existing=True)
            bg.inputs["Strength"].default_value = 1.15
            wl.new(env.outputs["Color"], bg.inputs["Color"])
        else:
            bg.inputs["Color"].default_value = (0.55, 0.7, 0.95, 1)
            bg.inputs["Strength"].default_value = 0.9
        wl.new(bg.outputs[0], wout.inputs["Surface"])
        bpy.ops.object.light_add(type="SUN", location=(ox + W / 2, oy + D / 2, 12.0))
        sun = bpy.context.active_object
        sun.data.energy = 5.5
        sun.data.angle = math.radians(2.5)
        sun.rotation_euler = (math.radians(48), math.radians(12), math.radians(35))
        rooms.append(
            {
                "id": "outdoor",
                "style": "outdoor",
                "ox": ox,
                "oy": oy,
                "W": W,
                "D": D,
                "H": 8.0,
                "cx": ox + W / 2,
                "cy": oy + D / 2,
                "z0": 0.0,
                "entry": (ox + 1.2, last["cy"], 1.55),
                "exit": (ox + W - 2.0, oy + D / 2, 1.7),
                "center": (ox + W / 2, oy + D / 2, 1.55),
                "outdoor": True,
            }
        )
    else:
        world = bpy.data.worlds.new("IndoorWorld")
        bpy.context.scene.world = world
        world.use_nodes = True
        wn, wl = world.node_tree.nodes, world.node_tree.links
        wn.clear()
        wout = wn.new("ShaderNodeOutputWorld")
        bg = wn.new("ShaderNodeBackground")
        bg.inputs["Color"].default_value = (0.62, 0.68, 0.78, 1)
        bg.inputs["Strength"].default_value = 0.55
        wl.new(bg.outputs[0], wout.inputs["Surface"])

    xs = [r["ox"] for r in rooms] + [r["ox"] + r["W"] for r in rooms]
    ys = [r["oy"] for r in rooms] + [r["oy"] + r["D"] for r in rooms]
    room_meta = {
        "W": float(max(xs) - min(xs)),
        "D": float(max(ys) - min(ys)),
        "H": H,
        "cx": float(0.5 * (min(xs) + max(xs))),
        "cy": float(0.5 * (min(ys) + max(ys))),
        "z0": 0.0,
        "mins": [float(min(xs)), float(min(ys)), 0.0],
        "rooms": rooms,
        "mode": "indoor_outdoor" if with_outdoor else "connected_rooms",
        "n_rooms": n_rooms,
        "origin": "procedural_flythrough_v2_photoreal",
        "pbr_root": str(pbr) if pbr else None,
    }
    print(f"[floorplan] rooms={len(rooms)} extent=({room_meta['W']:.1f}x{room_meta['D']:.1f}) pbr={bool(pbr)}", flush=True)
    return room_meta


def _catmull_rom(p0, p1, p2, p3, t):
    import numpy as np

    t2, t3 = t * t, t * t * t
    return 0.5 * (
        (2 * p1)
        + (-p0 + p2) * t
        + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2
        + (-p0 + 3 * p1 - 3 * p2 + p3) * t3
    )


def build_flythrough_waypoints(rooms: list[dict]) -> list[dict]:
    """Waypoints: enter → orbit around human → exit → next room…"""
    wps = []
    for i, r in enumerate(rooms):
        cx, cy, cz = r["center"]
        ex, ey, ez = r["entry"]
        ox, oy, oz = r["exit"]
        outdoor = bool(r.get("outdoor"))
        radius = 3.8 if outdoor else 2.35
        # Enter
        wps.append({"eye": (ex, ey, ez), "look": (cx, cy, cz), "room": i, "phase": "enter"})
        # Orbit samples around center
        n_orbit = 5 if outdoor else 4
        for k in range(n_orbit):
            ang = (2 * math.pi * k) / n_orbit + 0.3
            eye = (cx + radius * math.cos(ang), cy + radius * math.sin(ang), cz + (0.25 if outdoor else 0.1))
            wps.append({"eye": eye, "look": (cx, cy, cz), "room": i, "phase": "orbit"})
        # Exit toward next
        wps.append({"eye": (ox, oy, oz), "look": (cx + 0.5 * (ox - cx), cy + 0.5 * (oy - cy), cz), "room": i, "phase": "exit"})
    return wps


def load_flythrough_poses(num_frames: int, rooms: list[dict], n_cams: int = 3):
    """cam01 = smooth path through rooms; cam02+ = side observers per-room."""
    import numpy as np

    wps = build_flythrough_waypoints(rooms)
    eyes = np.array([w["eye"] for w in wps], dtype=np.float64)
    looks = np.array([w["look"] for w in wps], dtype=np.float64)
    # Densify with Catmull-Rom
    path_eyes = []
    path_looks = []
    nseg = max(1, len(eyes) - 1)
    samples_per = max(2, int(math.ceil(num_frames / nseg)))
    for i in range(nseg):
        i0 = max(0, i - 1)
        i1 = i
        i2 = min(len(eyes) - 1, i + 1)
        i3 = min(len(eyes) - 1, i + 2)
        for s in range(samples_per):
            t = s / samples_per
            path_eyes.append(_catmull_rom(eyes[i0], eyes[i1], eyes[i2], eyes[i3], t))
            path_looks.append(_catmull_rom(looks[i0], looks[i1], looks[i2], looks[i3], t))
    path_eyes = np.stack(path_eyes, axis=0)
    path_looks = np.stack(path_looks, axis=0)
    # Resample to exact num_frames
    idx = np.linspace(0, len(path_eyes) - 1, num_frames)
    ego = []
    room_of_frame = []
    for t in range(num_frames):
        j = float(idx[t])
        j0 = int(math.floor(j))
        j1 = min(len(path_eyes) - 1, j0 + 1)
        a = j - j0
        eye = (1 - a) * path_eyes[j0] + a * path_eyes[j1]
        look = (1 - a) * path_looks[j0] + a * path_looks[j1]
        ego.append(_look_at_c2w(eye, look))
        # nearest room by XY
        best_i, best_d = 0, 1e9
        for ri, r in enumerate(rooms):
            d = (eye[0] - r["cx"]) ** 2 + (eye[1] - r["cy"]) ** 2
            if d < best_d:
                best_d, best_i = d, ri
        room_of_frame.append(best_i)
    poses = {"cam01": np.stack(ego, axis=0)}

    # Exo cams: orbit slowly around active room center
    for c in range(1, max(1, n_cams)):
        traj = []
        base_ang = (2 * math.pi * (c - 1)) / max(1, n_cams - 1) + 0.4
        for t in range(num_frames):
            r = rooms[room_of_frame[t]]
            outdoor = bool(r.get("outdoor"))
            radius = 4.2 if outdoor else 2.6
            u = t / max(num_frames - 1, 1)
            ang = base_ang + 0.35 * u * 2 * math.pi
            eye = np.array(
                [
                    r["cx"] + radius * math.cos(ang),
                    r["cy"] + radius * math.sin(ang),
                    (1.85 if outdoor else 1.55) + 0.08 * math.sin(2 * math.pi * u),
                ]
            )
            look = np.array([r["cx"], r["cy"], 1.35 if not outdoor else 1.5])
            traj.append(_look_at_c2w(eye, look))
        poses[f"cam{c + 1:02d}"] = np.stack(traj, axis=0)
    return poses, room_of_frame


def _parse_rgb(s: str):
    parts = [float(x) for x in s.split(",")]
    if len(parts) != 3:
        return (0.85, 0.55, 0.40)
    return tuple(max(0.0, min(1.0, c)) for c in parts)


def import_room_humans(
    humans_spec: list[dict],
    num_frames: int,
    rooms: list[dict],
    *,
    texture_root: str | Path | None = None,
) -> int:
    """Import one OMOMO sequence per room with SMPLitex-adapted SMPL-X atlases."""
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
            # Ensure material UVMap node points at the imported layer name.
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
                for p in imported.data.polygons:
                    p.use_smooth = True
            imported.hide_render = True
            imported.hide_viewport = True
            total += 1
        nuv = 0
        for o in bpy.data.objects:
            if o.name.startswith(f"human_r{i}_") and o.data and getattr(o.data, "uv_layers", None):
                nuv = max(nuv, len(o.data.uv_layers))
        print(
            f"[human] room {i} ({room.get('style')}) frames={len(paths)} "
            f"tex={Path(tex_path).name if tex_path else 'flat'} uv_layers={nuv} "
            f"at ({cx:.1f},{cy:.1f}) motion_offset=({dx:.2f},{dy:.2f})",
            flush=True,
        )
    return total


def set_multi_human_frame(t: int, n_rooms: int):
    import bpy

    shown = 0
    for o in bpy.data.objects:
        if not o.name.startswith("human_r"):
            continue
        # human_r{i}_{t:04d}
        parts = o.name.split("_")
        show = False
        if len(parts) >= 3:
            try:
                ft = int(parts[-1])
                show = ft == t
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

    with_outdoor = args.mode == "indoor_outdoor"
    n_indoor = max(2, int(args.n_rooms))
    pbr_root = args.pbr_root or ""
    if not pbr_root:
        for cand in (
            Path(__file__).resolve().parents[2] / "assets/pbr",
            Path("/workspace/LBMCA/assets/pbr"),
            Path("/mnt/temp-data-volume/LBMCA/assets/pbr"),
        ):
            if cand.is_dir():
                pbr_root = str(cand)
                break
    tex_root = args.texture_root or ""
    if not tex_root:
        for cand in (
            Path(__file__).resolve().parents[2] / "models/smplitex/smplx_adapted",
            Path("/workspace/LBMCA/models/smplitex/smplx_adapted"),
            Path("/mnt/temp-data-volume/LBMCA/models/smplitex/smplx_adapted"),
        ):
            if cand.is_dir():
                tex_root = str(cand)
                break
    room_meta = build_connected_floorplan(
        n_indoor, args.seed, with_outdoor=with_outdoor, pbr_root=pbr_root or None
    )
    rooms = room_meta["rooms"]

    humans_spec = []
    if args.humans_json:
        humans_spec = json.loads(Path(args.humans_json).read_text())
    n_humans = 0
    if humans_spec:
        n_humans = import_room_humans(
            humans_spec, args.frames, rooms, texture_root=tex_root or None
        )

    poses, room_of_frame = load_flythrough_poses(args.frames, rooms, n_cams=int(args.n_cams))
    (out / "poses_c2w.json").write_text(
        json.dumps({k: v.tolist() for k, v in poses.items()})
    )
    (out / "room_of_frame.json").write_text(json.dumps(room_of_frame))
    (out / "floorplan.json").write_text(json.dumps(room_meta, indent=2))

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
            print(f"[warn] GPU setup failed: {e}", flush=True)
            scene.cycles.device = "CPU"
        scene.cycles.samples = int(args.samples)
        scene.cycles.use_adaptive_sampling = True
        scene.cycles.adaptive_threshold = 0.02
        scene.cycles.adaptive_min_samples = max(24, int(args.samples) // 8)
        scene.cycles.max_bounces = 4
        scene.cycles.transparent_max_bounces = 4
        scene.cycles.transmission_bounces = 2
        scene.cycles.caustics_reflective = False
        scene.cycles.caustics_refractive = False
        try:
            scene.render.use_persistent_data = True
        except Exception:
            pass
        if args.denoise:
            scene.cycles.use_denoising = True
            try:
                scene.cycles.denoiser = "OPTIX"
            except Exception:
                try:
                    scene.cycles.denoiser = "OPENIMAGEDENOISE"
                except Exception:
                    pass
        scene.view_settings.exposure = 0.05 if with_outdoor else 0.12
    scene.render.resolution_x = int(args.res)
    scene.render.resolution_y = int(args.res)
    scene.render.fps = int(args.fps)
    scene.render.image_settings.file_format = "PNG"
    scene.render.film_transparent = False

    cam_objs = {}
    for cam_id in sorted(poses.keys()):
        bpy.ops.object.camera_add()
        c = bpy.context.active_object
        c.name = cam_id
        c.data.lens = 28 if with_outdoor else 32
        c.data.sensor_width = 36.0
        c.data.clip_start = 0.05
        c.data.clip_end = 200.0
        cam_objs[cam_id] = c

    frame_roots = {}
    for cam_id in cam_objs:
        d = out / "frames" / cam_id
        d.mkdir(parents=True, exist_ok=True)
        frame_roots[cam_id] = d

    n_skip = n_render = 0
    for t in range(args.frames):
        scene.frame_set(t + 1)
        if n_humans > 0:
            set_multi_human_frame(t, len(rooms))
        for cam_id, cam_obj in cam_objs.items():
            rgb_path = frame_roots[cam_id] / f"{t:04d}.png"
            if args.resume and rgb_path.is_file() and rgb_path.stat().st_size > 0:
                n_skip += 1
                continue
            set_camera_from_c2w(cam_obj, poses[cam_id][t])
            scene.camera = cam_obj
            scene.render.filepath = str(rgb_path)
            bpy.ops.render.render(write_still=True)
            n_render += 1
            if n_render % 5 == 1 or t == args.frames - 1:
                print(f"[render] {cam_id} frame {t}/{args.frames - 1}", flush=True)
    print(f"[render] done rendered={n_render} skipped={n_skip}", flush=True)

    meta = {
        "frames": args.frames,
        "res": args.res,
        "seed": args.seed,
        "samples": args.samples,
        "mode": args.mode,
        "n_rooms": n_indoor,
        "n_cams": args.n_cams,
        "n_human_meshes": n_humans,
        "floorplan": room_meta,
        "pbr_root": pbr_root,
        "texture_root": tex_root,
        "generator": "blender_flythrough_render_v2_photoreal",
    }
    (out / "render_meta.json").write_text(json.dumps(meta, indent=2, default=str))
    print("[done]", out, flush=True)


if __name__ == "__main__":
    main()
