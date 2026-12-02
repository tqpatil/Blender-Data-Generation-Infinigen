"""Open Inf1 doors / windows so flythrough cameras never punch through panels."""

from __future__ import annotations

import math

_APERTURE_KEYS = (
    "door",
    "window",
    "curtain",
    "blind",
    "shutter",
    "french",
    "casement",
    "sash",
)
_KEEP_KEYS = ("frame", "jamb", "sill", "trim", "molding", "moulding", "handle", "knob")


def _mesh_aabb(o):
    from mathutils import Vector

    try:
        corners = [o.matrix_world @ Vector(c) for c in o.bound_box]
    except Exception:
        return None
    xs = [v.x for v in corners]
    ys = [v.y for v in corners]
    zs = [v.z for v in corners]
    return (min(xs), max(xs), min(ys), max(ys), min(zs), max(zs))


def open_all_apertures(objs=None) -> dict:
    """Hide blocking door/window panels and swing obvious door leaves open.

    Returns counts for logging.
    """
    import bpy

    if objs is None:
        objs = list(bpy.data.objects)
    n_hide = 0
    n_swing = 0
    for o in list(objs):
        if o.type != "MESH" or o.hide_render:
            continue
        if o.name.startswith("LB_") or "mixamo" in o.name.lower():
            continue
        name = o.name.lower()
        if not any(k in name for k in _APERTURE_KEYS):
            continue
        # Keep structural frames when name is clearly frame-only.
        if any(k in name for k in _KEEP_KEYS) and "door" not in name and "window" not in name:
            continue
        bb = _mesh_aabb(o)
        if bb is None:
            continue
        x0, x1, y0, y1, z0, z1 = bb
        sx, sy, sz = (x1 - x0), (y1 - y0), (z1 - z0)
        # Curtains / blinds / glass: always hide.
        if any(k in name for k in ("curtain", "blind", "shutter", "glass", "pane")):
            o.hide_render = True
            o.hide_viewport = True
            n_hide += 1
            continue
        # Thin vertical panel ≈ door leaf → swing open around +Z.
        thin = min(sx, sy) < 0.22 and sz > 1.2 and max(sx, sy) > 0.4
        if thin and "door" in name:
            try:
                # Hinge on the -Y edge of the panel (local approx via world).
                hinge_y = y0 if sy >= sx else 0.5 * (y0 + y1)
                hinge_x = x0 if sx < sy else 0.5 * (x0 + x1)
                # Translate so hinge sits at origin of rotation, then rotate.
                mw = o.matrix_world.copy()
                from mathutils import Matrix, Vector

                pivot = Vector((hinge_x, hinge_y, 0.5 * (z0 + z1)))
                T = Matrix.Translation(pivot)
                R = Matrix.Rotation(math.radians(95.0), 4, "Z")
                o.matrix_world = T @ R @ T.inverted() @ mw
                n_swing += 1
            except Exception:
                o.hide_render = True
                o.hide_viewport = True
                n_hide += 1
            continue
        # Windows / remaining door-ish blockers: hide the solid fill.
        if "window" in name or "door" in name:
            o.hide_render = True
            o.hide_viewport = True
            n_hide += 1
    print(f"[aperture] hide={n_hide} swing={n_swing}", flush=True)
    return {"hide": n_hide, "swing": n_swing}
