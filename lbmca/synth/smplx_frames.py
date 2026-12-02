"""Export a short SMPL-X mesh sequence (OBJ) for Blender LB renders.

Uses the official SMPLX_NEUTRAL_2020.npz + `smplx` package when available.
Falls back to template-mesh deformation if smplx/torch is missing.

Coordinate contract (Blender room):
  X right, Y depth, Z up, floor at z≈0, human standing ~1.7 m tall at room center.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

# SMPL/SMPL-X is Y-up → Blender room Z-up
_YUP_TO_ZUP = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.float64)


def _to_zup(verts: np.ndarray) -> np.ndarray:
    return np.asarray(verts, dtype=np.float64) @ _YUP_TO_ZUP.T


def _place_standing(
    verts: np.ndarray,
    *,
    x: float,
    y: float,
    target_height: float = 1.70,
) -> np.ndarray:
    """Center XY, put feet on z=0, scale to target height, translate to (x,y)."""
    v = np.asarray(verts, dtype=np.float64).copy()
    # center horizontally around origin before scaling
    v[:, 0] -= 0.5 * (v[:, 0].min() + v[:, 0].max())
    v[:, 1] -= 0.5 * (v[:, 1].min() + v[:, 1].max())
    z0, z1 = float(v[:, 2].min()), float(v[:, 2].max())
    h = max(z1 - z0, 1e-6)
    v *= target_height / h
    v[:, 2] -= v[:, 2].min()  # feet on floor
    v[:, 0] += x
    v[:, 1] += y
    return v


def export_smplx_frame_objs(
    model_path: Path,
    out_dir: Path,
    *,
    num_frames: int = 25,
    gender: str = "neutral",
    room_xy: tuple[float, float] = (5.0, 6.0),  # must match Blender room W/2, D/2
    walk_radius: float = 0.85,
    target_height: float = 1.70,
) -> dict[str, Any]:
    model_path = Path(model_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    info: dict[str, Any] = {
        "model_path": str(model_path),
        "out_dir": str(out_dir),
        "num_frames": num_frames,
        "mode": None,
        "paths": [],
        "room_xy": list(room_xy),
        "target_height": target_height,
    }

    cx, cy = room_xy

    # Prefer full SMPL-X layer if torch+smplx exist.
    try:
        import torch
        import smplx

        model_folder = model_path.parent
        nested = model_folder / "smplx"
        nested.mkdir(parents=True, exist_ok=True)
        target = nested / "SMPLX_NEUTRAL.npz"
        if not target.exists():
            try:
                target.symlink_to(model_path.resolve())
            except Exception:
                import shutil

                shutil.copy2(model_path, target)
        body = smplx.create(
            str(model_folder),
            model_type="smplx",
            gender=gender,
            use_face_contour=False,
            num_betas=10,
            ext="npz",
        )
        faces = body.faces.astype(np.int64)
        paths = []
        for t in range(num_frames):
            u = t / max(num_frames - 1, 1)
            body_pose = torch.zeros(1, 63)
            body_pose[0, 0] = 0.35 * np.sin(2 * np.pi * u)  # L hip
            body_pose[0, 3] = -0.35 * np.sin(2 * np.pi * u)  # R hip
            body_pose[0, 1] = 0.15 * np.sin(2 * np.pi * u + 0.5)
            # Drop arms from T-pose so framing isn't dominated by wingspan.
            # SMPL body_pose joints: 15=L shoulder, 16=R shoulder (approx axis-angle xyz).
            body_pose[0, 45] = 0.2  # L shoulder tweak
            body_pose[0, 46] = 1.2  # L arm down
            body_pose[0, 48] = 0.2
            body_pose[0, 49] = -1.2  # R arm down
            # Face roughly +Y (room depth) while walking a small circle.
            yaw = 0.4 * np.sin(2 * np.pi * u)
            global_orient = torch.tensor([[0.0, float(yaw), 0.0]], dtype=torch.float32)
            # Keep native Y-up output; we convert after.
            out = body(
                body_pose=body_pose,
                global_orient=global_orient,
                transl=torch.zeros(1, 3),
                return_verts=True,
            )
            verts = out.vertices[0].detach().cpu().numpy()
            verts = _to_zup(verts)
            ang = 2 * np.pi * u
            x = cx + walk_radius * np.sin(ang)
            y = cy + walk_radius * np.cos(ang) * 0.6
            verts = _place_standing(verts, x=float(x), y=float(y), target_height=target_height)
            dst = out_dir / f"frame_{t:04d}.obj"
            _write_obj(dst, verts, faces)
            paths.append(str(dst))
        info["mode"] = "smplx_torch"
        info["paths"] = paths
        info["ok"] = True
        (out_dir / "export_meta.json").write_text(json.dumps(info, indent=2))
        return info
    except Exception as e:
        info["smplx_torch_error"] = str(e)

    # Fallback: template mesh + rigid walk from npz v_template/f
    data = np.load(str(model_path), allow_pickle=True)
    verts0 = None
    faces = None
    for vk in ("v_template", "vertices", "v"):
        if vk in data:
            verts0 = np.asarray(data[vk], dtype=np.float64)
            break
    for fk in ("f", "faces"):
        if fk in data:
            faces = np.asarray(data[fk], dtype=np.int64)
            break
    if verts0 is None or faces is None:
        info["ok"] = False
        info["error"] = (
            f"Could not read v_template/f from {model_path}; keys={list(data.keys())[:30]}"
        )
        return info

    verts0 = _to_zup(verts0)
    # Soften T-pose wingspan without deleting arms (keep a clear humanoid silhouette).
    x_abs = np.abs(verts0[:, 0])
    fold = np.clip((x_abs - 0.28) / 0.7, 0.0, 1.0)
    verts0 = verts0.copy()
    verts0[:, 0] *= 1.0 - 0.35 * fold
    verts0[:, 1] += 0.04 * fold * np.sign(verts0[:, 0] + 1e-9)
    verts0[:, 2] -= 0.05 * fold  # drop hands slightly
    paths = []
    for t in range(num_frames):
        u = t / max(num_frames - 1, 1)
        ang = 2 * np.pi * u
        x = cx + walk_radius * np.sin(ang)
        y = cy + walk_radius * np.cos(ang) * 0.6
        verts = _place_standing(verts0, x=float(x), y=float(y), target_height=target_height)
        # subtle sway
        verts[:, 2] += 0.02 * abs(np.sin(2 * np.pi * u * 2))
        dst = out_dir / f"frame_{t:04d}.obj"
        _write_obj(dst, verts, faces)
        paths.append(str(dst))
    info["mode"] = "npz_template_walk"
    info["paths"] = paths
    info["ok"] = True
    (out_dir / "export_meta.json").write_text(json.dumps(info, indent=2))
    return info


_UV_CACHE: dict[str, Any] | None = None


def load_smplx_uv(
    uv_path: Path | None = None,
) -> dict[str, np.ndarray] | None:
    """Load SMPL-X UV (vt + per-face UV indices). Topology matches SMPLX faces."""
    global _UV_CACHE
    if _UV_CACHE is not None:
        return _UV_CACHE
    candidates: list[Path] = []
    if uv_path is not None:
        candidates.append(Path(uv_path))
    here = Path(__file__).resolve()
    root = here.parents[2]  # LBMCA/
    candidates.extend(
        [
            root / "models/smplx_uv/smplx_uv_cache.npz",
            root / "models/smplx_uv/smplx_uv.obj",
            Path("/workspace/LBMCA/models/smplx_uv/smplx_uv_cache.npz"),
            Path("/workspace/LBMCA/models/smplx_uv/smplx_uv.obj"),
            Path("/mnt/temp-data-volume/LBMCA/models/smplx_uv/smplx_uv_cache.npz"),
            Path("/mnt/temp-data-volume/LBMCA/models/smplx_uv/smplx_uv.obj"),
        ]
    )
    for p in candidates:
        if not p.exists():
            continue
        if p.suffix == ".npz":
            data = np.load(str(p))
            _UV_CACHE = {"vt": np.asarray(data["vt"]), "ft": np.asarray(data["ft"])}
            return _UV_CACHE
        if p.suffix == ".obj":
            vts: list[list[float]] = []
            fts: list[list[int]] = []
            with p.open() as f:
                for line in f:
                    if line.startswith("vt "):
                        parts = line.split()
                        vts.append([float(parts[1]), float(parts[2])])
                    elif line.startswith("f "):
                        ft = []
                        for tok in line.split()[1:4]:
                            bits = tok.split("/")
                            if len(bits) > 1 and bits[1]:
                                ft.append(int(bits[1]) - 1)
                        if len(ft) == 3:
                            fts.append(ft)
            if vts and fts:
                _UV_CACHE = {
                    "vt": np.asarray(vts, dtype=np.float64),
                    "ft": np.asarray(fts, dtype=np.int64),
                }
                return _UV_CACHE
    return None


def _write_obj(path: Path, verts, faces, *, uv: dict[str, np.ndarray] | None = None) -> None:
    verts = np.asarray(verts)
    faces = np.asarray(faces)
    if uv is None:
        uv = load_smplx_uv()
    with path.open("w") as f:
        f.write("# SMPL-X export (Z-up, feet on floor, optional UV)\n")
        for v in verts:
            f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        if uv is not None and len(uv["ft"]) == len(faces):
            for vt in uv["vt"]:
                f.write(f"vt {vt[0]:.6f} {vt[1]:.6f}\n")
            for face, ft in zip(faces, uv["ft"]):
                a, b, c = (int(face[0]) + 1, int(face[1]) + 1, int(face[2]) + 1)
                ta, tb, tc = (int(ft[0]) + 1, int(ft[1]) + 1, int(ft[2]) + 1)
                f.write(f"f {a}/{ta} {b}/{tb} {c}/{tc}\n")
        else:
            for face in faces:
                a, b, c = (int(face[0]) + 1, int(face[1]) + 1, int(face[2]) + 1)
                f.write(f"f {a} {b} {c}\n")
