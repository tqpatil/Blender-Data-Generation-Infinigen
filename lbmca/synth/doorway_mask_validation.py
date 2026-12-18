"""Independent aperture reference and dense binary-mask metrics."""

from __future__ import annotations

import numpy as np


def _triangle_depth(origin, directions, a, b, c):
    """Vector Möller–Trumbore intersections (signed ray distance)."""
    ab, ac = b - a, c - a
    cross = np.cross(directions, ac)
    det = cross @ ab
    valid = np.abs(det) > 1e-12
    inv = 1.0 / np.where(valid, det, 1.0)
    delta = origin - a
    u = (cross @ delta) * inv
    q = np.cross(delta, ab)
    v = (directions @ q) * inv
    return np.where(valid & (u >= 0) & (v >= 0) & (u + v <= 1), (ac @ q) * inv, np.nan)


def _quad_depth(origin, directions, quad):
    first = _triangle_depth(origin, directions, quad[0], quad[1], quad[2])
    second = _triangle_depth(origin, directions, quad[0], quad[2], quad[3])
    return np.where(np.isnan(first), second, first)


def reference_exit_depth(origin, rays, start, end, quads):
    """Independent triangle oracle, evaluated without a projected candidate gate."""
    first, second = quads
    inward = np.cross(first[1] - first[0], first[3] - first[0])
    inward /= np.linalg.norm(inward)
    span = (second[0] - first[0]) @ inward
    side = (origin - first[0]) @ inward / span
    t_a = _quad_depth(origin, rays, first)
    t_b = _quad_depth(origin, rays, second)
    if side <= 0:
        entry, exit_ = t_a, t_b
        entered = entry >= 0
    elif side >= 1:
        entry, exit_ = t_b, t_a
        entered = entry >= 0
    else:
        forward = (rays @ inward) / span > 0
        exit_ = np.where(forward, t_b, t_a)
        entry = np.zeros_like(exit_)
        # Test each visible start against the four side faces of the throat.
        # A visible exit implies both the near clip and this point are in the
        # slab. Test half-spaces directly, independently of interpolated UVs.
        p = origin + start[:, None] * rays
        entered = np.ones(len(rays), dtype=bool)
        center = quads.mean(axis=(0, 1))
        for i in range(4):
            j = (i + 1) % 4
            n = np.cross(first[j] - first[i], second[i] - first[i])
            entered &= (((p - first[i]) @ n) * ((center - first[i]) @ n)) > 0
    good = entered & (exit_ > entry) & (exit_ > start) & (exit_ + 0.01 <= end)
    return np.where(good, exit_, np.nan)


def reference_opening_depth(origin, rays, start, end, quads):
    """Dense triangle oracle with a near-clip point-in-throat test."""
    first, second = quads
    axis = np.cross(first[1] - first[0], first[3] - first[0])
    span = (second[0] - first[0]) @ axis
    p = origin + start[:, None] * rays
    side = ((p - first[0]) @ axis) / span
    forward = (rays @ axis) / span > 0
    # From outside the slab, intersect just the first plane encountered.
    # From inside the slab, only use the outgoing face of the open throat.
    inside = (side > 0) & (side < 1)
    center = quads.mean(axis=(0, 1))
    for i in range(4):
        j = (i + 1) % 4
        n = np.cross(first[j] - first[i], second[i] - first[i])
        inside &= (((p - first[i]) @ n) * ((center - first[i]) @ n)) > 0
    take_first = (side <= 0) | (inside & ~forward)
    take_second = (side >= 1) | (inside & forward)
    depths = np.where(take_first, _quad_depth(origin, rays, first),
                      np.where(take_second, _quad_depth(origin, rays, second), np.nan))
    return np.where((depths >= start) & (depths <= end), depths, np.nan)


def compare_rgb_aperture(mask, corners, tolerance_px):
    """Check a manually traced mouth, allowing tolerance on its four edges."""
    yy, xx = np.indices(mask.shape)
    polygon = np.asarray(corners, dtype=float)
    edges = np.roll(polygon, -1, axis=0) - polygon
    (ax, ay), (bx, by) = edges[:2]
    orientation = np.sign(ax * by - ay * bx)
    signed = np.stack([
        orientation * (dx * (yy + .5 - y) - dy * (xx + .5 - x)) / np.hypot(dx, dy)
        for (x, y), (dx, dy) in zip(polygon, edges, strict=True)
    ])
    inside = (signed >= 0).all(axis=0)
    core = (signed > tolerance_px).all(axis=0)
    # Measure spill near this opening only: other visible doors are legitimate.
    outside = ~((signed >= -tolerance_px).all(axis=0))
    low, high = polygon.min(axis=0) - 2 * tolerance_px, polygon.max(axis=0) + 2 * tolerance_px
    local = (xx + .5 >= low[0]) & (xx + .5 <= high[0]) & (yy + .5 >= low[1]) & (yy + .5 <= high[1])
    return {
        "traced_coverage": float(mask[inside].mean()),
        "core_coverage": float(mask[core].mean()),
        "local_spill_rate": int(np.count_nonzero(mask & outside & local)) / int(inside.sum()),
    }


def _rates(tp, tn, fp, fn):
    return {
        "iou": tp / (tp + fp + fn) if tp + fp + fn else None,
        "fn_rate": fn / (tp + fn) if tp + fn else None,
        "fp_rate": fp / (tn + fp) if tn + fp else None,
        "painted_leakage": fp / (tp + fp) if tp + fp else None,
    }


def compare_masks(actual, expected):
    from scipy.ndimage import binary_erosion, distance_transform_edt

    if actual.shape != expected.shape or actual.ndim != 2:
        raise ValueError(f"mismatched mask shapes: {actual.shape}, {expected.shape}")
    a, b = np.asarray(actual, dtype=bool), np.asarray(expected, dtype=bool)
    tp, tn, fp, fn = (int(np.count_nonzero(m)) for m in (a & b, ~a & ~b, a & ~b, ~a & b))
    directed = [None, None]
    if a.any() and b.any():
        edge_a = a & ~binary_erosion(a)
        edge_b = b & ~binary_erosion(b)
        directed = [
            float(np.percentile(distance_transform_edt(~edge_b)[edge_a], 95)),
            float(np.percentile(distance_transform_edt(~edge_a)[edge_b], 95)),
        ]
    return dict(tp=tp, tn=tn, fp=fp, fn=fn, boundary_p95_px=directed, **_rates(tp, tn, fp, fn))


def summarize_frames(scores):
    totals = {k: sum(row[k] for row in scores) for k in ("tp", "tn", "fp", "fn")}
    large = [r for r in scores if r["tp"] + r["fn"] >= 100]
    failures = [
        r["frame"] for r in scores
        if (
            (r["tp"] + r["fn"] == 0 and r["fp"] > 0)
            or (
                r["tp"] + r["fn"] >= 100
                and (r["iou"] < 0.95 or any(v is None or v > 1 for v in r["boundary_p95_px"]))
            )
        )
    ]
    rates = _rates(**totals)
    passed = bool(large) and not failures and all(
        rates[k] is not None and rates[k] < 0.005
        for k in ("fn_rate", "fp_rate", "painted_leakage")
    )
    return {
        **totals, **rates, "n_checked": sum(totals.values()), "passed": passed,
        "failed_frames": failures, "n_frames": len(scores),
        "n_reference_empty": sum(r["tp"] + r["fn"] == 0 for r in scores),
        "frames": scores,
    }
