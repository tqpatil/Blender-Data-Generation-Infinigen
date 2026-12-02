"""Blender (bpy) script: procedural indoor room + LB/ego-exo multi-cam Cycles render.

Run inside Blender:
  blender -b -P blender_lb_render.py -- --out /path --frames 25 --res 512 --seed 0 [--humans DIR]

Designed to stay cheap at scale (thousands of seed×scene jobs): procedural materials
only (no heavy asset downloads), adaptive Cycles, cameras locked onto the human.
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
    ap.add_argument("--frames", type=int, default=25)
    ap.add_argument("--res", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--samples", type=int, default=64, help="Cycles samples (budget)")
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--humans", default="", help="Dir with frame_XXXX.obj/.ply meshes")
    ap.add_argument(
        "--blend",
        default="",
        help="Optional Infinigen/Blender .blend environment (skips procedural room)",
    )
    ap.add_argument("--room-w", type=float, default=10.0)
    ap.add_argument("--room-d", type=float, default=12.0)
    ap.add_argument("--room-h", type=float, default=3.2)
    ap.add_argument("--engine", default="CYCLES", choices=["CYCLES", "EEVEE"])
    ap.add_argument(
        "--human-color",
        default="0.85,0.55,0.40",
        help="RGB 0-1 for human material",
    )
    ap.add_argument(
        "--gt",
        action="store_true",
        help="Export depth/normal/flow/object-index/occlusion GT alongside RGB",
    )
    ap.add_argument(
        "--denoise",
        action="store_true",
        default=True,
        help="Enable Cycles denoising (OIDN/OptiX)",
    )
    ap.add_argument("--no-denoise", action="store_false", dest="denoise")
    ap.add_argument(
        "--cam-radius",
        type=float,
        default=2.2,
        help="Orbit radius around human (meters); keeps cams inside room",
    )
    ap.add_argument(
        "--orbit-turns",
        type=float,
        default=0.65,
        help="Ego orbit revolutions over the clip (lower = slower camera)",
    )
    ap.add_argument(
        "--n-cams",
        type=int,
        default=3,
        help="Number of cameras to render (1 ego + n-1 exo)",
    )
    ap.add_argument(
        "--texture",
        default="",
        help="Optional SMPLitex/SMPL-X atlas PNG for the human",
    )
    ap.add_argument(
        "--dump-room",
        default="",
        help="If set, write room JSON to this path and exit (no render)",
    )
    ap.add_argument(
        "--resume",
        action="store_true",
        help="Skip cam/frame pairs whose RGB PNG already exists under --out",
    )
    ap.add_argument(
        "--outdoor",
        action="store_true",
        help="Nature/outdoor mode: terrain height sampling, sun/sky, no indoor ceiling cams",
    )
    return ap.parse_args(argv)


def _room_from_scene_bounds(fallback_w: float, fallback_d: float, fallback_h: float):
    """Estimate the *indoor* floor plan from an Infinigen blend.

    Full-scene AABB is too big (includes outdoor props / ceiling extras) and
    causes cameras/humans to sit outside the actual room. Prefer wall/floor
    named meshes; otherwise use robust XY percentiles near the floor plane.
    """
    import bpy
    import numpy as np
    from mathutils import Vector

    prefer_keys = ("wall", "floor", "ceiling", "room", "slab", "window", "door")
    preferred = []
    all_pts = []
    for o in bpy.data.objects:
        if o.type != "MESH" or o.name.startswith("human_"):
            continue
        name = o.name.lower()
        try:
            corners = []
            for c in o.bound_box:
                v = o.matrix_world @ Vector(c)
                corners.append([v.x, v.y, v.z])
        except Exception:
            continue
        if not corners:
            continue
        all_pts.extend(corners)
        if any(k in name for k in prefer_keys):
            preferred.extend(corners)

    pts = preferred if len(preferred) >= 8 else all_pts
    if len(pts) < 8:
        return {
            "W": fallback_w,
            "D": fallback_d,
            "H": fallback_h,
            "cx": fallback_w / 2.0,
            "cy": fallback_d / 2.0,
            "z0": 0.0,
            "origin": "fallback",
        }
    arr = np.asarray(pts, dtype=np.float64)
    # Floor ≈ low-Z band; keep points near floor for XY room extent.
    z_lo = float(np.percentile(arr[:, 2], 5))
    z_hi = float(np.percentile(arr[:, 2], 95))
    floor_band = arr[(arr[:, 2] >= z_lo - 0.2) & (arr[:, 2] <= z_lo + 1.2)]
    xy = floor_band[:, :2] if len(floor_band) >= 16 else arr[:, :2]
    # Robust box: 10–90 percentile shrinks outdoor outliers.
    x0, y0 = np.percentile(xy, 10, axis=0)
    x1, y1 = np.percentile(xy, 90, axis=0)
    # Expand slightly so walls sit outside the walkable box.
    pad = 0.15
    x0, y0, x1, y1 = float(x0 - pad), float(y0 - pad), float(x1 + pad), float(y1 + pad)
    W = float(max(x1 - x0, 2.5))
    D = float(max(y1 - y0, 2.5))
    # Cap absurd rooms (bad blends) to a sensible indoor size.
    if W > 14.0 or D > 14.0:
        cx0 = 0.5 * (x0 + x1)
        cy0 = 0.5 * (y0 + y1)
        W, D = min(W, 8.0), min(D, 8.0)
        x0, y0 = cx0 - W / 2.0, cy0 - D / 2.0
        x1, y1 = cx0 + W / 2.0, cy0 + D / 2.0
    H = float(min(max(z_hi - z_lo, 2.4), 4.0))
    return {
        "W": W,
        "D": D,
        "H": H,
        "mins": [x0, y0, z_lo],
        "maxs": [x1, y1, z_lo + H],
        "cx": float(0.5 * (x0 + x1)),
        "cy": float(0.5 * (y0 + y1)),
        "z0": z_lo,
        "origin": "blend_indoor_percentiles",
    }


def _inject_indoor_fill_lights(room: dict) -> None:
    """Ensure Inf1 coarse rooms are not pitch-black; add soft ceiling/side fill."""
    import bpy

    W = float(room["W"])
    D = float(room["D"])
    H = float(room["H"])
    z0 = float(room.get("z0", 0.0))
    cx = float(room.get("cx", W / 2.0))
    cy = float(room.get("cy", D / 2.0))
    mins = room.get("mins")
    if mins is not None:
        x0, y0 = float(mins[0]), float(mins[1])
    else:
        x0, y0 = cx - W / 2.0, cy - D / 2.0

    # Soft ambient world so shadowed corners aren't crushed to black.
    world = bpy.context.scene.world
    if world is None:
        world = bpy.data.worlds.new("LBWorld")
        bpy.context.scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg is None:
        bg = world.node_tree.nodes.new("ShaderNodeBackground")
        out = world.node_tree.nodes.get("World Output") or world.node_tree.nodes.new(
            "ShaderNodeOutputWorld"
        )
        world.node_tree.links.new(bg.outputs[0], out.inputs["Surface"])
    # Keep existing color if present; bump strength into a usable range.
    strength = float(bg.inputs["Strength"].default_value)
    if strength < 0.35:
        bg.inputs["Strength"].default_value = 0.55
    col = list(bg.inputs["Color"].default_value)
    if sum(col[:3]) < 0.15:
        bg.inputs["Color"].default_value = (0.55, 0.58, 0.65, 1.0)

    def _area(name, loc, size, energy, rot=(0.0, 0.0, 0.0)):
        if name in bpy.data.objects:
            return
        bpy.ops.object.light_add(type="AREA", location=loc, rotation=rot)
        lamp = bpy.context.active_object
        lamp.name = name
        lamp.data.energy = energy
        lamp.data.size = size
        lamp.data.color = (1.0, 0.97, 0.92)
        return lamp

    _area(
        "LB_ceiling_fill",
        (cx, cy, z0 + H - 0.12),
        size=max(2.5, 0.45 * min(W, D)),
        energy=280.0,
    )
    _area(
        "LB_side_fill_a",
        (x0 + 0.35, cy, z0 + H * 0.62),
        size=1.6,
        energy=90.0,
        rot=(0.0, 1.2, 0.0),
    )
    _area(
        "LB_side_fill_b",
        (x0 + W - 0.35, cy, z0 + H * 0.55),
        size=1.4,
        energy=70.0,
        rot=(0.0, -1.2, 0.0),
    )
    print("[lights] injected ceiling/side fill + world ambient", flush=True)


def _inject_outdoor_sun_sky(room: dict) -> None:
    """Photoreal outdoor lighting: sky dome + sun (no indoor ceiling fills)."""
    import bpy
    import math

    # Remove any leftover indoor fill lights from prior runs / shared scripts.
    for name in ("LB_ceiling_fill", "LB_side_fill_a", "LB_side_fill_b"):
        ob = bpy.data.objects.get(name)
        if ob is not None:
            bpy.data.objects.remove(ob, do_unlink=True)

    world = bpy.context.scene.world
    if world is None:
        world = bpy.data.worlds.new("LBOutdoorWorld")
        bpy.context.scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    # Daylight sky
    bg.inputs["Color"].default_value = (0.55, 0.72, 0.95, 1.0)
    bg.inputs["Strength"].default_value = 1.15
    nt.links.new(bg.outputs[0], out.inputs["Surface"])

    z0 = float(room.get("z0", 0.0))
    cx = float(room.get("cx", 0.0))
    cy = float(room.get("cy", 0.0))
    if "LB_sun" not in bpy.data.objects:
        bpy.ops.object.light_add(
            type="SUN",
            location=(cx, cy, z0 + 40.0),
            rotation=(math.radians(45.0), math.radians(15.0), math.radians(30.0)),
        )
        sun = bpy.context.active_object
        sun.name = "LB_sun"
        sun.data.energy = 5.5
        sun.data.angle = math.radians(1.2)
        sun.data.color = (1.0, 0.96, 0.88)
    print("[lights] injected outdoor sun + sky", flush=True)


def _room_from_outdoor_terrain(fallback_w: float, fallback_d: float, fallback_h: float):
    """Place activity on the *top* of terrain via downward raycasts (not AABB underside)."""
    import bpy
    import numpy as np
    from mathutils import Vector

    depsgraph = bpy.context.evaluated_depsgraph_get()
    prefer_keys = (
        "terrain",
        "ground",
        "mountain",
        "landscape",
        "landtile",
        "opaque",
        "dirt",
        "sand",
        "soil",
        "rock",
    )
    skip_keys = ("atmosphere", "cloud", "water", "liquid", "camera", "light", "human_")

    all_pts = []
    prefer_pts = []
    for o in bpy.data.objects:
        if o.type != "MESH" or o.hide_render:
            continue
        name = o.name.lower()
        if any(k in name for k in skip_keys):
            continue
        try:
            for c in o.bound_box:
                v = o.matrix_world @ Vector(c)
                all_pts.append([v.x, v.y, v.z])
                if any(k in name for k in prefer_keys):
                    prefer_pts.append([v.x, v.y, v.z])
        except Exception:
            continue

    pts = prefer_pts if len(prefer_pts) >= 8 else all_pts
    if len(pts) < 8:
        return {
            "W": fallback_w,
            "D": fallback_d,
            "H": fallback_h,
            "cx": 0.0,
            "cy": 0.0,
            "z0": 0.0,
            "mins": [-fallback_w / 2, -fallback_d / 2, 0.0],
            "maxs": [fallback_w / 2, fallback_d / 2, fallback_h],
            "outdoor": True,
            "origin": "outdoor_fallback",
        }

    arr = np.asarray(pts, dtype=np.float64)
    # Broad outdoor footprint (don't shrink to indoor 8x8).
    x0, y0 = np.percentile(arr[:, :2], 5, axis=0)
    x1, y1 = np.percentile(arr[:, :2], 95, axis=0)
    cx = float(0.5 * (x0 + x1))
    cy = float(0.5 * (y0 + y1))
    # Keep a usable walkable patch around the densest terrain center.
    span = float(min(x1 - x0, y1 - y0))
    half = 0.5 * float(np.clip(span * 0.35, 10.0, 28.0))
    x0, x1 = cx - half, cx + half
    y0, y1 = cy - half, cy + half
    W = float(x1 - x0)
    D = float(y1 - y0)

    z_hi = float(np.percentile(arr[:, 2], 99))
    z_lo_bound = float(np.percentile(arr[:, 2], 1))
    # Dense ray grid → top surface heights.
    hits = []
    n = 14
    for i in range(n):
        for j in range(n):
            u = (i + 0.5) / n
            v = (j + 0.5) / n
            x = x0 + u * (x1 - x0)
            y = y0 + v * (y1 - y0)
            origin = (x, y, z_hi + 80.0)
            direction = (0.0, 0.0, -1.0)
            hit, loc, _n, _idx, obj, _m = bpy.context.scene.ray_cast(
                depsgraph, origin, direction, distance=(z_hi - z_lo_bound) + 160.0
            )
            if not hit or obj is None:
                continue
            oname = obj.name.lower()
            if any(k in oname for k in skip_keys):
                continue
            hits.append([loc.x, loc.y, loc.z])

    if len(hits) < 8:
        # Fallback: use high-Z surface of preferred meshes (top), not low underside.
        z0 = float(np.percentile(arr[:, 2], 70))
        origin = "outdoor_aabb_top"
    else:
        harr = np.asarray(hits, dtype=np.float64)
        z0 = float(np.median(harr[:, 2]))
        # Re-center on solid hits.
        cx = float(np.median(harr[:, 0]))
        cy = float(np.median(harr[:, 1]))
        x0, x1 = cx - half, cx + half
        y0, y1 = cy - half, cy + half
        W = float(x1 - x0)
        D = float(y1 - y0)
        origin = "outdoor_raycast_top"

    H = 12.0  # open sky vertical budget for cams
    room = {
        "W": W,
        "D": D,
        "H": H,
        "mins": [x0, y0, z0],
        "maxs": [x1, y1, z0 + H],
        "cx": cx,
        "cy": cy,
        "z0": z0,
        "outdoor": True,
        "origin": origin,
        "n_terrain_hits": int(len(hits)),
        "cam_radius": float(min(6.0, max(3.0, 0.22 * min(W, D)))),
    }
    print(f"[outdoor] room={room}", flush=True)
    return room


def _terrain_height_at(x: float, y: float, z_hint: float):
    """Downward raycast to top terrain surface near (x,y). Returns float or None."""
    import bpy

    depsgraph = bpy.context.evaluated_depsgraph_get()
    origin = (float(x), float(y), float(z_hint) + 80.0)
    hit, loc, _n, _idx, obj, _m = bpy.context.scene.ray_cast(
        depsgraph, origin, (0.0, 0.0, -1.0), distance=200.0
    )
    if not hit or obj is None:
        return None
    name = obj.name.lower()
    if any(k in name for k in ("atmosphere", "cloud", "camera", "light", "human_")):
        return None
    return float(loc.z)


def load_blend_environment(
    blend_path: str, fallback_w, fallback_d, fallback_h, *, outdoor: bool = False
):
    import bpy

    path = Path(blend_path)
    if not path.exists():
        raise FileNotFoundError(blend_path)
    bpy.ops.wm.open_mainfile(filepath=str(path))
    # Drop existing cameras; we inject LB cams.
    for o in list(bpy.data.objects):
        if o.type == "CAMERA":
            bpy.data.objects.remove(o, do_unlink=True)
    if outdoor:
        room = _room_from_outdoor_terrain(fallback_w, fallback_d, fallback_h)
        _inject_outdoor_sun_sky(room)
    else:
        room = _room_from_scene_bounds(fallback_w, fallback_d, fallback_h)
        _inject_indoor_fill_lights(room)
    print(f"[blend] loaded {path} outdoor={outdoor} room={room}", flush=True)
    return room


def _ensure_cycles_gpu():
    import bpy

    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "CUDA"
    prefs.get_devices()
    for d in prefs.devices:
        d.use = d.type in {"CUDA", "OPTIX"}
    bpy.context.scene.cycles.device = "GPU"


def _noise_bsdf(
    name: str,
    base_rgb,
    *,
    roughness: float = 0.5,
    metallic: float = 0.0,
    scale: float = 8.0,
    contrast: float = 0.15,
    wood_grain: bool = False,
):
    """Procedural material: cheap, scalable, no external textures."""
    import bpy

    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nodes = nt.nodes
    links = nt.links
    nodes.clear()
    out = nodes.new("ShaderNodeOutputMaterial")
    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    tex_coord = nodes.new("ShaderNodeTexCoord")
    mapping = nodes.new("ShaderNodeMapping")
    noise = nodes.new("ShaderNodeTexNoise")
    ramp = nodes.new("ShaderNodeValToRGB")
    mix = nodes.new("ShaderNodeMixRGB")
    bump = nodes.new("ShaderNodeBump")

    mapping.inputs["Scale"].default_value = (scale, scale * (3.0 if wood_grain else 1.0), scale)
    noise.inputs["Scale"].default_value = 5.0 if wood_grain else 3.5
    noise.inputs["Detail"].default_value = 8.0
    noise.inputs["Roughness"].default_value = 0.55
    # slight color variation around base
    r, g, b = base_rgb
    ramp.color_ramp.elements[0].position = 0.35
    ramp.color_ramp.elements[0].color = (
        max(0, r - contrast),
        max(0, g - contrast),
        max(0, b - contrast),
        1,
    )
    ramp.color_ramp.elements[1].position = 0.75
    ramp.color_ramp.elements[1].color = (
        min(1, r + contrast),
        min(1, g + contrast),
        min(1, b + contrast),
        1,
    )
    mix.blend_type = "MIX"
    mix.inputs["Fac"].default_value = 0.65
    mix.inputs["Color1"].default_value = (*base_rgb, 1.0)

    links.new(tex_coord.outputs["Object"], mapping.inputs["Vector"])
    links.new(mapping.outputs["Vector"], noise.inputs["Vector"])
    links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
    links.new(ramp.outputs["Color"], mix.inputs["Color2"])
    links.new(mix.outputs["Color"], bsdf.inputs["Base Color"])
    links.new(noise.outputs["Fac"], bump.inputs["Height"])
    bump.inputs["Strength"].default_value = 0.08 if wood_grain else 0.04
    links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    bsdf.inputs["Roughness"].default_value = roughness
    if "Metallic" in bsdf.inputs:
        bsdf.inputs["Metallic"].default_value = metallic
    links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return m


def _mat(name: str, color, roughness: float = 0.5, metallic: float = 0.0):
    return _noise_bsdf(name, color, roughness=roughness, metallic=metallic, scale=4.0)


def _box(name, loc, scale, mat):
    import bpy

    bpy.ops.mesh.primitive_cube_add(location=loc, scale=scale)
    obj = bpy.context.active_object
    obj.name = name
    if obj.data.materials:
        obj.data.materials[0] = mat
    else:
        obj.data.materials.append(mat)
    return obj


def build_room(W: float, D: float, H: float, seed: int):
    import bpy
    import random

    rng = random.Random(seed)
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()

    wall = _noise_bsdf("wall", (0.86, 0.84, 0.79), roughness=0.9, scale=2.5, contrast=0.04)
    floor = _noise_bsdf(
        "floor",
        (0.42, 0.28, 0.14),
        roughness=0.32,
        scale=22.0,
        contrast=0.28,
        wood_grain=True,
    )
    wood = _noise_bsdf(
        "wood", (0.38, 0.24, 0.12), roughness=0.4, scale=10.0, contrast=0.1, wood_grain=True
    )
    fabric = _noise_bsdf("fabric", (0.18, 0.28, 0.48), roughness=0.85, scale=6.0, contrast=0.08)
    metal = _noise_bsdf("metal", (0.72, 0.72, 0.74), roughness=0.22, metallic=0.85, scale=3.0)

    _box("floor", (W / 2, D / 2, -0.05), (W / 2, D / 2, 0.05), floor)
    _box("ceil", (W / 2, D / 2, H + 0.05), (W / 2, D / 2, 0.05), wall)
    t = 0.08
    _box("wall_s", (W / 2, -t, H / 2), (W / 2, t, H / 2), wall)
    _box("wall_n", (W / 2, D + t, H / 2), (W / 2, t, H / 2), wall)
    _box("wall_w", (-t, D / 2, H / 2), (t, D / 2, H / 2), wall)
    _box("wall_e", (W + t, D / 2, H / 2), (t, D / 2, H / 2), wall)

    # Window emission panel
    bpy.ops.mesh.primitive_plane_add(size=1.0, location=(W - 0.05, D / 2, H * 0.55))
    win = bpy.context.active_object
    win.name = "window"
    win.scale = (0.02, 1.8, 1.1)
    win.rotation_euler = (0, math.radians(90), 0)
    em = bpy.data.materials.new("window_emit")
    em.use_nodes = True
    nt = em.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    emis = nt.nodes.new("ShaderNodeEmission")
    emis.inputs["Color"].default_value = (1.0, 0.97, 0.90, 1)
    emis.inputs["Strength"].default_value = 18.0
    nt.links.new(emis.outputs[0], out.inputs[0])
    win.data.materials.append(em)

    # Furniture kept off the human walk circle at room center.
    _box("table", (W * 0.78, D * 0.28, 0.4), (0.7, 0.45, 0.05), wood)
    for dx, dy in [(-0.55, -0.32), (0.55, -0.32), (-0.55, 0.32), (0.55, 0.32)]:
        _box(
            f"leg_{dx}_{dy}",
            (W * 0.78 + dx * 0.5, D * 0.28 + dy * 0.5, 0.2),
            (0.04, 0.04, 0.2),
            wood,
        )
    _box("sofa", (W * 0.22, D * 0.82, 0.35), (1.05, 0.42, 0.35), fabric)
    _box("shelf", (W * 0.90, D * 0.72, 1.0), (0.22, 0.55, 1.0), wood)
    _box("lamp_pole", (W * 0.18, D * 0.22, 0.8), (0.04, 0.04, 0.8), metal)
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.18, location=(W * 0.18, D * 0.22, 1.55))
    lamp = bpy.context.active_object
    lamp.name = "lamp_shade"
    lamp.data.materials.append(fabric)
    rug = _noise_bsdf(
        "rug", (0.55, 0.18, 0.14), roughness=0.95, scale=4.0, contrast=0.12
    )
    _box("rug", (W / 2, D / 2, 0.01), (1.6, 1.2, 0.01), rug)

    for i in range(6):
        x = rng.uniform(0.7, W - 0.7)
        y = rng.uniform(0.7, D - 0.7)
        if (x - W / 2) ** 2 + (y - D / 2) ** 2 < 2.8**2:
            continue
        _box(
            f"box_{i}",
            (x, y, 0.15),
            (rng.uniform(0.15, 0.32), rng.uniform(0.15, 0.32), rng.uniform(0.1, 0.22)),
            wood if i % 2 == 0 else fabric,
        )

    # Lighting: soft ceiling + warm window key + fill
    bpy.ops.object.light_add(type="AREA", location=(W / 2, D / 2, H - 0.08))
    lit = bpy.context.active_object
    lit.data.energy = 450
    lit.data.size = 4.0
    lit.data.color = (1.0, 0.98, 0.94)
    bpy.ops.object.light_add(type="AREA", location=(W - 0.15, D / 2, H * 0.55))
    key = bpy.context.active_object
    key.data.energy = 700
    key.data.size = 2.2
    key.data.color = (1.0, 0.95, 0.85)
    key.rotation_euler = (0, math.radians(90), 0)
    bpy.ops.object.light_add(type="AREA", location=(0.3, D * 0.3, H * 0.7))
    fill = bpy.context.active_object
    fill.data.energy = 200
    fill.data.size = 3.0
    fill.data.color = (0.85, 0.9, 1.0)

    # World ambient so silhouettes never go pure black
    world = bpy.data.worlds.new("World")
    bpy.context.scene.world = world
    world.use_nodes = True
    wn = world.node_tree.nodes
    wl = world.node_tree.links
    wn.clear()
    wout = wn.new("ShaderNodeOutputWorld")
    bg = wn.new("ShaderNodeBackground")
    bg.inputs["Color"].default_value = (0.55, 0.62, 0.75, 1)
    bg.inputs["Strength"].default_value = 1.2
    wl.new(bg.outputs[0], wout.inputs["Surface"])

    return {"W": W, "D": D, "H": H}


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
    R = np.stack([right, down, forward], axis=1)
    c2w = np.eye(4, dtype=np.float64)
    c2w[:3, :3] = R
    c2w[:3, 3] = eye
    return c2w


def _human_centroid(t: int):
    import bpy
    import numpy as np

    name = f"human_{t:04d}"
    obj = bpy.data.objects.get(name)
    if obj is None or obj.type != "MESH":
        return None
    # world-space bbox center
    pts = [obj.matrix_world @ v.co for v in obj.data.vertices]
    if not pts:
        return None
    arr = np.array([[p.x, p.y, p.z] for p in pts], dtype=np.float64)
    return arr.mean(axis=0)


def load_poses_or_make(
    num_frames: int,
    room: dict,
    seed: int,
    look_targets=None,
    *,
    n_cams: int = 3,
    orbit_turns: float = 0.65,
):
    """LB/ego-exo poses. If look_targets[t] given, every camera aims at the human."""
    import numpy as np

    W, D, H = room["W"], room["D"], room["H"]
    cx = float(room.get("cx", W / 2.0))
    cy = float(room.get("cy", D / 2.0))
    z0 = float(room.get("z0", 0.0))
    outdoor = bool(room.get("outdoor"))
    mins = room.get("mins")
    if mins is not None:
        x0, y0 = float(mins[0]), float(mins[1])
        x1, y1 = x0 + W, y0 + D
    else:
        x0, y0, x1, y1 = 0.0, 0.0, W, D
    poses = {}
    turns = float(max(0.15, orbit_turns))
    n_cams = max(1, int(n_cams))

    def tgt_at(t):
        if look_targets is not None and look_targets[t] is not None:
            return np.asarray(look_targets[t], dtype=np.float64)
        return np.array([cx, cy, z0 + 1.0], dtype=np.float64)

    # Indoor: stay off walls. Outdoor: soft patch margin only.
    wall_m = 0.6 if outdoor else 1.05
    z_lo = z0 + (1.25 if outdoor else 1.15)
    z_hi = z0 + (4.5 if outdoor else max(1.6, H - 0.35))

    def _clamp_eye(eye, tgt):
        """Keep camera in bounds and at least 1.35m from look target."""
        eye = np.asarray(eye, dtype=np.float64).copy()
        eye[0] = float(np.clip(eye[0], x0 + wall_m, x1 - wall_m))
        eye[1] = float(np.clip(eye[1], y0 + wall_m, y1 - wall_m))
        # Outdoor: follow local terrain under the camera so we never dig underground.
        if outdoor:
            ground = _terrain_height_at(float(eye[0]), float(eye[1]), z0)
            if ground is not None:
                eye[2] = float(np.clip(eye[2], ground + 1.25, ground + 4.5))
            else:
                eye[2] = float(np.clip(eye[2], z_lo, z_hi))
        else:
            eye[2] = float(np.clip(eye[2], z_lo, z_hi))
        delta = eye - tgt
        dist = float(np.linalg.norm(delta[:2]))
        min_r = 1.6 if outdoor else 1.35
        if dist < min_r:
            if dist < 1e-6:
                delta[:2] = np.array([min_r, 0.0])
            else:
                delta[:2] *= min_r / dist
            eye[:2] = tgt[:2] + delta[:2]
            eye[0] = float(np.clip(eye[0], x0 + wall_m, x1 - wall_m))
            eye[1] = float(np.clip(eye[1], y0 + wall_m, y1 - wall_m))
            if outdoor:
                ground = _terrain_height_at(float(eye[0]), float(eye[1]), z0)
                if ground is not None:
                    eye[2] = float(np.clip(eye[2], ground + 1.25, ground + 4.5))
        return eye

    # Orbit radius must fit indoors with margin so cams never sit past walls.
    max_r = 0.5 * min(W, D) - wall_m
    default_r = 4.0 if outdoor else 2.2
    radius = float(min(float(room.get("cam_radius", default_r)), max(1.25, max_r)))
    heights = (
        [1.55, 1.70, 1.85, 2.05, 2.25, 2.50, 1.65, 1.95, 2.80, 1.45]
        if outdoor
        else [1.40, 1.50, 1.58, 1.65, 1.72, 1.80, 1.55, 1.68, 1.90, 1.45]
    )

    # Ego: slow orbit around human, clamped inside the room / outdoor patch
    ego = []
    for t in range(num_frames):
        u = t / max(num_frames - 1, 1)
        tgt = tgt_at(t)
        ang = 2 * math.pi * turns * u
        eye = np.array(
            [
                tgt[0] + radius * math.cos(ang),
                tgt[1] + radius * math.sin(ang),
                z0 + (1.55 if outdoor else 1.38) + 0.08 * math.sin(2 * ang),
            ],
            dtype=np.float64,
        )
        ego.append(_look_at_c2w(_clamp_eye(eye, tgt), tgt))
    poses["cam01"] = np.stack(ego, axis=0)

    # Exo: slow azimuth drift around the current human.
    n_exo = max(0, n_cams - 1)
    for i in range(n_exo):
        cam = f"cam{i + 2:02d}"
        traj = []
        base_ang = (2.0 * math.pi * i) / max(n_exo, 1) + 0.2
        r_i = radius * (0.92 + 0.08 * ((i % 3) / 2.0))
        hz = z0 + heights[i % len(heights)]
        for t in range(num_frames):
            u = t / max(num_frames - 1, 1)
            tgt = tgt_at(t)
            ang = base_ang + 0.55 * turns * math.sin(2 * math.pi * u + i * 0.4)
            eye = np.array(
                [
                    tgt[0] + r_i * math.cos(ang),
                    tgt[1] + r_i * math.sin(ang),
                    hz + 0.03 * math.sin(2 * math.pi * turns * u),
                ],
                dtype=np.float64,
            )
            traj.append(_look_at_c2w(_clamp_eye(eye, tgt), tgt))
        poses[cam] = np.stack(traj, axis=0)
    print(f"[cams] n_cams={n_cams} orbit_turns={turns:.2f} radius={radius:.2f}", flush=True)
    return poses


def _clear_view(eye, tgt, exclude_prefix: str = "human_") -> bool:
    """True if a ray from eye→tgt hits nothing (or only the human) before the target."""
    import bpy
    import numpy as np

    eye = np.asarray(eye, dtype=np.float64)
    tgt = np.asarray(tgt, dtype=np.float64)
    direction = tgt - eye
    dist = float(np.linalg.norm(direction))
    if dist < 1e-4:
        return False
    direction = direction / dist
    depsgraph = bpy.context.evaluated_depsgraph_get()
    hit, _loc, _n, _idx, obj, _m = bpy.context.scene.ray_cast(
        depsgraph,
        eye.tolist(),
        direction.tolist(),
        distance=max(0.05, dist - 0.12),
    )
    if not hit:
        return True
    return bool(obj is not None and obj.name.startswith(exclude_prefix))


def refine_poses_line_of_sight(poses: dict, look_targets, room: dict) -> dict:
    """Re-angle blocked cameras so they actually see the human."""
    import math
    import numpy as np

    if look_targets is None:
        return poses
    W, D, H = room["W"], room["D"], room["H"]
    z0 = float(room.get("z0", 0.0))
    outdoor = bool(room.get("outdoor"))
    mins = room.get("mins")
    if mins is not None:
        x0, y0 = float(mins[0]), float(mins[1])
        x1, y1 = x0 + W, y0 + D
    else:
        x0, y0, x1, y1 = 0.0, 0.0, W, D
    wall_m = 0.6 if outdoor else 1.05
    max_r = 0.5 * min(W, D) - wall_m
    default_r = 4.0 if outdoor else 2.2
    radius = float(min(float(room.get("cam_radius", default_r)), max(1.25, max_r)))
    z_lo = z0 + (1.25 if outdoor else 1.2)
    z_hi = z0 + (4.5 if outdoor else max(1.6, H - 0.35))
    n_fix = 0
    out = {}
    for cam_id, traj in poses.items():
        fixed = []
        for t, c2w in enumerate(traj):
            eye = np.asarray(c2w[:3, 3], dtype=np.float64)
            tgt = np.asarray(look_targets[t], dtype=np.float64)
            if _clear_view(eye, tgt):
                fixed.append(c2w)
                continue
            best = None
            base_ang = math.atan2(eye[1] - tgt[1], eye[0] - tgt[0])
            for k in range(16):
                ang = base_ang + (k / 16.0) * 2.0 * math.pi
                for r_scale in (1.0, 0.85, 0.7, 1.15, 1.35):
                    r = radius * r_scale
                    cand = np.array(
                        [
                            tgt[0] + r * math.cos(ang),
                            tgt[1] + r * math.sin(ang),
                            float(np.clip(eye[2], z_lo, z_hi)),
                        ],
                        dtype=np.float64,
                    )
                    cand[0] = float(np.clip(cand[0], x0 + wall_m, x1 - wall_m))
                    cand[1] = float(np.clip(cand[1], y0 + wall_m, y1 - wall_m))
                    if outdoor:
                        ground = _terrain_height_at(float(cand[0]), float(cand[1]), z0)
                        if ground is not None:
                            cand[2] = float(
                                np.clip(cand[2], ground + 1.25, ground + 4.5)
                            )
                    if _clear_view(cand, tgt):
                        best = _look_at_c2w(cand, tgt)
                        break
                if best is not None:
                    break
            if best is None:
                # Last resort: pull camera toward room center, still looking at human.
                cx = float(room.get("cx", 0.5 * (x0 + x1)))
                cy = float(room.get("cy", 0.5 * (y0 + y1)))
                cand = np.array([cx, cy, z0 + (1.85 if outdoor else 1.55)], dtype=np.float64)
                if outdoor:
                    ground = _terrain_height_at(cx, cy, z0)
                    if ground is not None:
                        cand[2] = ground + 1.85
                best = _look_at_c2w(cand, tgt)
            fixed.append(best)
            n_fix += 1
        out[cam_id] = np.stack(fixed, axis=0)
    print(f"[cams] line-of-sight refined frames={n_fix}", flush=True)
    return out


def _parse_rgb(s: str):
    parts = [float(x) for x in s.split(",")]
    if len(parts) != 3:
        return (0.95, 0.40, 0.18)
    return tuple(max(0.0, min(1.0, c)) for c in parts)


def _normalize_human_object(obj, room: dict, color_rgb, *, keep_xy: bool = True):
    """Force Z-up, feet on floor, ~1.7m tall, XY inside the room."""
    import bpy
    import numpy as np
    from mathutils import Vector

    if obj.type != "MESH" or not obj.data.vertices:
        return
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    def _bounds():
        c = np.array([[v.co.x, v.co.y, v.co.z] for v in obj.data.vertices], dtype=np.float64)
        mn = c.min(axis=0)
        mx = c.max(axis=0)
        return c, mn, mx, np.maximum(mx - mn, 1e-6)

    coords, mins, maxs, size = _bounds()
    # Pick the tallest axis as "up" and rotate into +Z.
    up_axis = int(np.argmax(size))
    if up_axis == 1:  # Y-up → rotate +90° about X
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.transform.rotate(value=math.radians(90), orient_axis="X")
        bpy.ops.object.mode_set(mode="OBJECT")
        bpy.ops.object.transform_apply(location=False, rotation=True, scale=False)
        coords, mins, maxs, size = _bounds()
    elif up_axis == 0:  # X-up → rotate -90° about Y
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.transform.rotate(value=math.radians(-90), orient_axis="Y")
        bpy.ops.object.mode_set(mode="OBJECT")
        bpy.ops.object.transform_apply(location=False, rotation=True, scale=False)
        coords, mins, maxs, size = _bounds()

    height = float(size[2])
    target_h = 1.70
    scale = target_h / max(height, 1e-6)
    if scale > 50 or scale < 0.02:
        scale = target_h / max(float(size.max()), 1e-6)
    obj.scale = (scale, scale, scale)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)

    coords, mins, maxs, size = _bounds()
    center_xy = 0.5 * (mins[:2] + maxs[:2])
    cx = float(room.get("cx", room["W"] / 2.0))
    cy = float(room.get("cy", room["D"] / 2.0))
    z0 = float(room.get("z0", 0.0))
    rmins = room.get("mins")
    if rmins is not None:
        x0, y0 = float(rmins[0]), float(rmins[1])
        x1, y1 = x0 + room["W"], y0 + room["D"]
    else:
        x0, y0, x1, y1 = 0.0, 0.0, room["W"], room["D"]
    # Keep authored walk path only when clearly inside the room; otherwise snap.
    inside = x0 + 0.6 < center_xy[0] < x1 - 0.6 and y0 + 0.6 < center_xy[1] < y1 - 0.6
    if keep_xy and inside:
        dx = dy = 0.0
    else:
        dx, dy = cx - float(center_xy[0]), cy - float(center_xy[1])
    dz = z0 - float(mins[2])
    for v in obj.data.vertices:
        v.co += Vector((dx, dy, dz))
    obj.data.update()

    # Outdoor: snap feet to actual terrain surface (z0 is only a median estimate).
    if room.get("outdoor"):
        coords, mins, maxs, size = _bounds()
        foot_x = float(0.5 * (mins[0] + maxs[0]))
        foot_y = float(0.5 * (mins[1] + maxs[1]))
        hit_z = _terrain_height_at(foot_x, foot_y, z0)
        if hit_z is not None:
            dz2 = hit_z - float(mins[2])
            if abs(dz2) > 1e-4:
                for v in obj.data.vertices:
                    v.co.z += dz2
                obj.data.update()
                print(
                    f"[outdoor] snapped {obj.name} feet to terrain z={hit_z:.3f}",
                    flush=True,
                )

    mat = bpy.data.materials.new(name=f"{obj.name}_mat")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        # Photoreal skin: diffuse + SSS, no emission (emission washed out Inf1 rooms).
        bsdf.inputs["Base Color"].default_value = (*color_rgb, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.48
        if "Specular IOR Level" in bsdf.inputs:
            bsdf.inputs["Specular IOR Level"].default_value = 0.35
        elif "Specular" in bsdf.inputs:
            bsdf.inputs["Specular"].default_value = 0.35
        if "Emission Strength" in bsdf.inputs:
            bsdf.inputs["Emission Strength"].default_value = 0.0
        if "Emission Color" in bsdf.inputs:
            bsdf.inputs["Emission Color"].default_value = (0.0, 0.0, 0.0, 1.0)
        elif "Emission" in bsdf.inputs:
            bsdf.inputs["Emission"].default_value = (0.0, 0.0, 0.0, 1.0)
        if "Subsurface Weight" in bsdf.inputs:
            bsdf.inputs["Subsurface Weight"].default_value = 0.18
            if "Subsurface Radius" in bsdf.inputs:
                bsdf.inputs["Subsurface Radius"].default_value = (1.0, 0.2, 0.1)
        elif "Subsurface" in bsdf.inputs:
            bsdf.inputs["Subsurface"].default_value = 0.12
    if obj.data.materials:
        obj.data.materials[0] = mat
    else:
        obj.data.materials.append(mat)


def _human_textured_bsdf(name: str, texture_path: Path | None, fallback_color):
    import bpy

    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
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
    else:
        bsdf.inputs["Base Color"].default_value = (*fallback_color, 1.0)
    return mat


def import_human_frames(
    humans_dir: str,
    num_frames: int,
    room: dict,
    color_rgb,
    *,
    texture_path: str | Path | None = None,
):
    """Import OMOMO frame OBJs with a fixed frame-0 offset (preserves walk)."""
    import bpy
    import numpy as np
    from mathutils import Vector

    hdir = Path(humans_dir)
    if not hdir.is_dir():
        return 0
    cx = float(room.get("cx", room["W"] / 2.0))
    cy = float(room.get("cy", room["D"] / 2.0))
    z0 = float(room.get("z0", 0.0))
    mat = _human_textured_bsdf(
        "human_mat",
        Path(texture_path) if texture_path else None,
        color_rgb,
    )
    dx = dy = dz = 0.0
    offset_ready = False
    fixed_scale: float | None = None
    n_ok = 0
    for t in range(num_frames):
        imported = None
        for ext in (".obj", ".ply"):
            p = hdir / f"frame_{t:04d}{ext}"
            if not p.exists():
                p = hdir / f"{t:04d}{ext}"
            if not p.exists():
                continue
            before = set(bpy.data.objects)
            try:
                if ext == ".obj":
                    # Our OBJs are authored Z-up / Y-forward (Blender room coords).
                    try:
                        bpy.ops.wm.obj_import(
                            filepath=str(p),
                            forward_axis="Y",
                            up_axis="Z",
                        )
                    except TypeError:
                        bpy.ops.wm.obj_import(filepath=str(p))
                else:
                    bpy.ops.wm.ply_import(filepath=str(p))
            except Exception as e:
                print(f"[human] import failed {p}: {e}", flush=True)
                continue
            new_objs = [o for o in bpy.data.objects if o not in before and o.type == "MESH"]
            if not new_objs and bpy.context.selected_objects:
                new_objs = [o for o in bpy.context.selected_objects if o.type == "MESH"]
            if not new_objs:
                continue
            imported = new_objs[0]
            for extra in new_objs[1:]:
                bpy.data.objects.remove(extra, do_unlink=True)
            break
        if imported is None:
            print(f"[human] missing frame {t}", flush=True)
            continue
        imported.name = f"human_{t:04d}"
        bpy.context.view_layer.objects.active = imported
        imported.select_set(True)
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
        coords = np.array([[v.co.x, v.co.y, v.co.z] for v in imported.data.vertices], dtype=np.float64)
        mins, maxs = coords.min(0), coords.max(0)
        size = np.maximum(maxs - mins, 1e-6)
        # OMOMO OBJs are authored Z-up. Never AABB-rotate — bent/crouch poses
        # make Y or X the tallest axis and would flip the character.
        if fixed_scale is None:
            # Prefer Z height; fall back to max span if frame-0 is nearly flat.
            z_h = float(size[2])
            fixed_scale = 1.70 / max(z_h, 1e-6)
            if fixed_scale > 50 or fixed_scale < 0.02 or z_h < 0.35:
                fixed_scale = 1.70 / max(float(size.max()), 1e-6)
        imported.scale = (fixed_scale, fixed_scale, fixed_scale)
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
        if room.get("outdoor"):
            coords = np.array([[v.co.x, v.co.y, v.co.z] for v in imported.data.vertices], dtype=np.float64)
            mins = coords.min(0)
            foot_x = float(0.5 * (mins[0] + coords.max(0)[0]))
            foot_y = float(0.5 * (mins[1] + coords.max(0)[1]))
            hit_z = _terrain_height_at(foot_x, foot_y, z0)
            if hit_z is not None:
                dz2 = hit_z - float(mins[2])
                if abs(dz2) > 1e-4:
                    for v in imported.data.vertices:
                        v.co.z += dz2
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
        imported.pass_index = 1
        imported.hide_render = True
        imported.hide_viewport = True
        n_ok += 1
        if t == 0 or t == num_frames - 1:
            pts = [imported.matrix_world @ v.co for v in imported.data.vertices]
            xs = [p.x for p in pts]
            ys = [p.y for p in pts]
            zs = [p.z for p in pts]
            print(
                f"[human] {imported.name} xyz=[{min(xs):.2f},{min(ys):.2f},{min(zs):.2f}].."
                f"[{max(xs):.2f},{max(ys):.2f},{max(zs):.2f}] "
                f"verts={len(imported.data.vertices)}",
                flush=True,
            )
    if n_ok > 0:
        _fit_human_trajectory_into_room(num_frames, room)
    print(
        f"[human] imported {n_ok}/{num_frames} motion_offset=({dx:.2f},{dy:.2f}) "
        f"tex={Path(texture_path).name if texture_path else 'flat'}",
        flush=True,
    )
    return n_ok


def _fit_human_trajectory_into_room(num_frames: int, room: dict) -> None:
    """Recenter + scale the whole human clip into the indoor walk disk."""
    import bpy
    import numpy as np
    from mathutils import Vector

    cents = []
    objs = []
    for t in range(num_frames):
        obj = bpy.data.objects.get(f"human_{t:04d}")
        if obj is None or obj.type != "MESH":
            continue
        pts = [obj.matrix_world @ v.co for v in obj.data.vertices]
        if not pts:
            continue
        xs, ys = [p.x for p in pts], [p.y for p in pts]
        cents.append((0.5 * (min(xs) + max(xs)), 0.5 * (min(ys) + max(ys))))
        objs.append(obj)
    if len(cents) < 2:
        return
    arr = np.asarray(cents, dtype=np.float64)
    traj_c = arr.mean(axis=0)
    span = float(np.linalg.norm(arr.max(axis=0) - arr.min(axis=0))) + 1e-6
    cx = float(room.get("cx", room["W"] / 2.0))
    cy = float(room.get("cy", room["D"] / 2.0))
    target_span = min(2.2, max(0.5, 0.30 * min(room["W"], room["D"])))
    scale = min(1.0, target_span / span)
    for obj, (hx, hy) in zip(objs, cents):
        dx = (hx - traj_c[0]) * scale
        dy = (hy - traj_c[1]) * scale
        delta = Vector((cx + dx - hx, cy + dy - hy, 0.0))
        for v in obj.data.vertices:
            v.co += delta
        obj.data.update()
    print(
        f"[human] fitted trajectory scale={scale:.3f} span={span:.2f}->{target_span:.2f} "
        f"center=({cx:.2f},{cy:.2f})",
        flush=True,
    )


def set_human_frame(t: int):
    import bpy

    target = f"human_{t:04d}"
    shown = 0
    for o in bpy.data.objects:
        if not o.name.startswith("human_"):
            continue
        show = o.name == target
        # Force visibility through every Blender hide channel; update depsgraph.
        o.hide_render = not show
        o.hide_viewport = not show
        o.hide_set(not show)
        if show:
            o.hide_render = False
            o.hide_viewport = False
            o.hide_set(False)
            shown += 1
    bpy.context.view_layer.update()
    if shown != 1:
        print(f"[human] WARN frame {t}: shown={shown} expected 1", flush=True)


def _enable_gt_passes(scene, out: Path):
    """Enable depth/normal/vector/object-index passes + compositor File Outputs."""
    import bpy

    vl = scene.view_layers[0]
    vl.use_pass_z = True
    vl.use_pass_normal = True
    vl.use_pass_vector = True
    vl.use_pass_object_index = True
    vl.use_pass_mist = False

    # Human pass index for panoptic/instance mask.
    for o in bpy.data.objects:
        if o.name.startswith("human_"):
            o.pass_index = 1
        elif o.type == "MESH":
            o.pass_index = 0

    scene.use_nodes = True
    nt = scene.node_tree
    nt.nodes.clear()
    rl = nt.nodes.new("CompositorNodeRLayers")
    rl.location = (0, 0)

    def _file_out(slot_name: str, folder: str, exr: bool = True):
        fo = nt.nodes.new("CompositorNodeOutputFile")
        fo.base_path = str(out / "gt" / folder)
        fo.format.file_format = "OPEN_EXR" if exr else "PNG"
        if exr:
            fo.format.color_depth = "32"
            fo.format.color_mode = "RGBA"
        else:
            fo.format.color_mode = "BW"
        fo.file_slots[0].path = "frame_"
        fo.location = (400, 200 - 120 * len([n for n in nt.nodes if n.type == "OUTPUT_FILE"]))
        return fo

    # RGB composite still goes through default Composite + our PNG write_still.
    comp = nt.nodes.new("CompositorNodeComposite")
    comp.location = (400, 300)
    if "Image" in rl.outputs:
        nt.links.new(rl.outputs["Image"], comp.inputs["Image"])

    depth_out = _file_out("Depth", "depth")
    if "Depth" in rl.outputs:
        nt.links.new(rl.outputs["Depth"], depth_out.inputs[0])
    elif "Z" in rl.outputs:
        nt.links.new(rl.outputs["Z"], depth_out.inputs[0])

    normal_out = _file_out("Normal", "normal")
    if "Normal" in rl.outputs:
        nt.links.new(rl.outputs["Normal"], normal_out.inputs[0])

    flow_out = _file_out("Vector", "flow")
    if "Vector" in rl.outputs:
        nt.links.new(rl.outputs["Vector"], flow_out.inputs[0])

    idx_out = _file_out("IndexOB", "panoptic", exr=False)
    idx_out.format.file_format = "PNG"
    idx_out.format.color_mode = "BW"
    if "IndexOB" in rl.outputs:
        # Map object index 0/1 into visible gray levels.
        mapn = nt.nodes.new("CompositorNodeMapRange")
        mapn.inputs["From Min"].default_value = 0.0
        mapn.inputs["From Max"].default_value = 1.0
        mapn.inputs["To Min"].default_value = 0.0
        mapn.inputs["To Max"].default_value = 1.0
        mapn.location = (220, -200)
        nt.links.new(rl.outputs["IndexOB"], mapn.inputs["Value"])
        nt.links.new(mapn.outputs["Value"], idx_out.inputs[0])

    (out / "gt").mkdir(parents=True, exist_ok=True)
    for sub in ("depth", "normal", "flow", "panoptic", "occlusion"):
        (out / "gt" / sub).mkdir(parents=True, exist_ok=True)


def _write_occlusion_from_depth(out: Path, cam_id: str, t: int) -> None:
    """Cheap occlusion proxy: high-frequency depth edges (contact/occlusion boundaries)."""
    try:
        import numpy as np
    except Exception:
        return
    depth_dir = out / "gt" / "depth"
    # Compositor names files like frame_0001.exr (1-indexed frame_current).
    candidates = sorted(depth_dir.glob("*.exr")) + sorted(depth_dir.glob("*.png"))
    if not candidates:
        return
    # Prefer the newest file written for this render call.
    src = max(candidates, key=lambda p: p.stat().st_mtime)
    try:
        import bpy

        img = bpy.data.images.load(str(src))
        w, h = img.size
        pixels = np.array(img.pixels[:], dtype=np.float32).reshape(h, w, -1)
        bpy.data.images.remove(img)
        depth = pixels[..., 0]
        # Sobel-ish edge magnitude.
        gx = np.zeros_like(depth)
        gy = np.zeros_like(depth)
        gx[:, 1:-1] = depth[:, 2:] - depth[:, :-2]
        gy[1:-1, :] = depth[2:, :] - depth[:-2, :]
        edge = np.sqrt(gx * gx + gy * gy)
        thr = float(np.percentile(edge, 92))
        occ = (edge >= thr).astype(np.float32)
        # Save as EXR via numpy + OpenEXR if available; else PNG via imageio/png.
        dst_dir = out / "gt" / "occlusion" / cam_id
        dst_dir.mkdir(parents=True, exist_ok=True)
        dst = dst_dir / f"{t:04d}.png"
        # Pack into blender image and save.
        img2 = bpy.data.images.new(f"occ_{cam_id}_{t}", width=w, height=h, alpha=False, float_buffer=True)
        rgba = np.stack([occ, occ, occ, np.ones_like(occ)], axis=-1).reshape(-1)
        img2.pixels = rgba.tolist()
        img2.filepath_raw = str(dst)
        img2.file_format = "PNG"
        img2.save()
        bpy.data.images.remove(img2)
    except Exception as e:
        print(f"[gt] occlusion skip {cam_id}/{t}: {e}", flush=True)


def main():
    import bpy
    import numpy as np

    args = _parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    color_rgb = _parse_rgb(args.human_color)

    outdoor = bool(getattr(args, "outdoor", False))
    if args.blend:
        room = load_blend_environment(
            args.blend, args.room_w, args.room_d, args.room_h, outdoor=outdoor
        )
    else:
        room = build_room(args.room_w, args.room_d, args.room_h, args.seed)
    if outdoor:
        room["outdoor"] = True
    # Outdoor default radius is larger; only override when caller passes a value.
    if outdoor and float(args.cam_radius) <= 2.5:
        room["cam_radius"] = float(room.get("cam_radius", 4.0))
    else:
        room["cam_radius"] = float(args.cam_radius)

    if args.dump_room:
        dump = Path(args.dump_room)
        dump.parent.mkdir(parents=True, exist_ok=True)
        dump.write_text(json.dumps(room, indent=2))
        print(f"[dump-room] {dump} {room}", flush=True)
        return

    n_humans = 0
    if args.humans:
        n_humans = import_human_frames(
            args.humans,
            args.frames,
            room,
            color_rgb,
            texture_path=args.texture or None,
        )

    look_targets = None
    if n_humans > 0:
        look_targets = []
        for t in range(args.frames):
            c = _human_centroid(t)
            if c is None:
                c = np.array(
                    [room.get("cx", room["W"] / 2), room.get("cy", room["D"] / 2), room.get("z0", 0.0) + 1.0]
                )
            else:
                c = c.copy()
                c[2] = max(c[2], float(room.get("z0", 0.0)) + 0.95)
            look_targets.append(c)

    poses = load_poses_or_make(
        args.frames,
        room,
        args.seed,
        look_targets=look_targets,
        n_cams=int(getattr(args, "n_cams", 3)),
        orbit_turns=float(getattr(args, "orbit_turns", 0.65)),
    )
    try:
        poses = refine_poses_line_of_sight(poses, look_targets, room)
    except Exception as e:
        print(f"[cams] LOS refine skipped: {e}", flush=True)
    pose_dump = {cam: arr.tolist() for cam, arr in poses.items()}
    (out / "poses_c2w.json").write_text(json.dumps(pose_dump))

    scene = bpy.context.scene
    scene.render.engine = "CYCLES" if args.engine == "CYCLES" else "BLENDER_EEVEE"
    try:
        scene.view_settings.view_transform = "Filmic"
        scene.view_settings.look = "Medium High Contrast"
        scene.view_settings.exposure = 0.65
        scene.view_settings.gamma = 1.0
    except Exception:
        pass
    if args.engine == "CYCLES":
        try:
            _ensure_cycles_gpu()
        except Exception as e:
            print(f"[warn] GPU Cycles setup failed: {e}; using CPU", flush=True)
            scene.cycles.device = "CPU"
        scene.cycles.samples = int(args.samples)
        scene.cycles.use_adaptive_sampling = True
        scene.cycles.adaptive_threshold = 0.01
        scene.cycles.adaptive_min_samples = max(32, int(args.samples) // 8)
        if getattr(args, "denoise", True):
            scene.cycles.use_denoising = True
            # Prefer OptiX on NVIDIA A10; fall back to OpenImageDenoise.
            try:
                scene.cycles.denoiser = "OPTIX"
            except Exception:
                try:
                    scene.cycles.denoiser = "OPENIMAGEDENOISE"
                except Exception:
                    pass
            scene.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
        scene.view_settings.view_transform = "Filmic"
        scene.view_settings.look = "Medium High Contrast"
        # Outdoor sun+sky is brighter; keep indoor rooms slightly lifted.
        scene.view_settings.exposure = 0.05 if room.get("outdoor") else 0.25
    scene.render.resolution_x = int(args.res)
    scene.render.resolution_y = int(args.res)
    scene.render.fps = int(args.fps)
    scene.render.image_settings.file_format = "PNG"
    scene.render.film_transparent = False
    scene.render.use_motion_blur = False

    if args.gt:
        _enable_gt_passes(scene, out)

    cam_objs = {}
    for cam_id in sorted(poses.keys()):
        bpy.ops.object.camera_add()
        c = bpy.context.active_object
        c.name = cam_id
        c.data.lens = 35
        c.data.sensor_width = 36.0
        c.data.clip_start = 0.05
        c.data.clip_end = 100.0
        cam_objs[cam_id] = c

    frame_roots = {}
    for cam_id in cam_objs:
        d = out / "frames" / cam_id
        d.mkdir(parents=True, exist_ok=True)
        frame_roots[cam_id] = str(d)

    n_skip = 0
    n_render = 0
    for t in range(args.frames):
        scene.frame_set(t + 1)
        if args.humans:
            set_human_frame(t)
        for cam_id, cam_obj in cam_objs.items():
            rgb_path = Path(frame_roots[cam_id]) / f"{t:04d}.png"
            if args.resume and rgb_path.is_file() and rgb_path.stat().st_size > 0:
                n_skip += 1
                print(f"[skip] {cam_id} frame {t}", flush=True)
                continue
            set_camera_from_c2w(cam_obj, poses[cam_id][t])
            scene.camera = cam_obj
            # Tag compositor outputs with cam/frame via base_path swap.
            if args.gt and scene.use_nodes:
                for node in scene.node_tree.nodes:
                    if node.type != "OUTPUT_FILE":
                        continue
                    # base_path already points at gt/<pass>; nest by camera.
                    base = Path(bpy.path.abspath(node.base_path))
                    # Keep leaf pass name (depth/normal/flow/panoptic).
                    pass_name = base.name
                    if pass_name in {"depth", "normal", "flow", "panoptic"}:
                        node.base_path = str(out / "gt" / pass_name / cam_id) + "/"
                        node.file_slots[0].path = f"{t:04d}_"
            scene.render.filepath = str(rgb_path)
            bpy.ops.render.render(write_still=True)
            if args.gt:
                _write_occlusion_from_depth(out, cam_id, t)
            n_render += 1
            print(f"[render] {cam_id} frame {t}", flush=True)
    print(f"[render] done rendered={n_render} skipped={n_skip}", flush=True)

    meta = {
        "frames": args.frames,
        "res": args.res,
        "seed": args.seed,
        "samples": args.samples,
        "engine": args.engine,
        "denoise": bool(getattr(args, "denoise", True)),
        "gt": bool(args.gt),
        "cam_radius": float(args.cam_radius),
        "room": room,
        "humans": bool(args.humans),
        "n_human_frames": n_humans,
        "look_at_human": look_targets is not None,
        "generator": "blender_lb_render_procedural_indoor_v3",
        "gt_modalities": (
            ["rgb", "depth", "normal", "flow", "panoptic", "occlusion"] if args.gt else ["rgb"]
        ),
        "infinigen_note": (
            "Indoor-constrained multi-cam Cycles render; humans fitted into room AABB; "
            "optional GT depth/normal/flow/panoptic/occlusion."
        ),
    }
    (out / "render_meta.json").write_text(json.dumps(meta, indent=2))
    print("[done]", out, flush=True)


if __name__ == "__main__":
    main()
