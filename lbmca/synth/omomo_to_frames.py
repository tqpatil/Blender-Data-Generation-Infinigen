"""Convert real OMOMO motion sequences into per-frame OBJ meshes (SMPL-X).

Supports:
  - Official OMOMO .p / joblib dumps (dict of sequences)
  - Already-split .npz AMASS-like files with poses / body_pose / transl
  - Fallback synthetic walk if nothing loadable (keeps pipeline unblocked)

Coordinate contract matches smplx_frames.py: Blender Z-up, feet on floor.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from lbmca.synth.smplx_frames import _to_zup, _write_obj, export_smplx_frame_objs

_YUP_TO_ZUP = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.float64)


def _try_joblib_load(path: Path):
    try:
        import joblib

        return joblib.load(path)
    except Exception:
        pass
    try:
        import pickle

        with path.open("rb") as f:
            return pickle.load(f)
    except Exception:
        return None


def _discover_omomo_sources(raw_root: Path) -> list[Path]:
    if not raw_root.exists():
        return []
    cands: list[Path] = []
    for pat in ("**/*.p", "**/*.pkl", "**/*.pickle", "**/*.npz"):
        cands.extend(raw_root.glob(pat))
    # Prefer larger files (real motion dumps)
    cands = sorted({p.resolve() for p in cands}, key=lambda p: -p.stat().st_size)
    return cands


def _sequences_from_obj(obj: Any, default_name: str = "seq0") -> list[tuple[str, dict]]:
    """Normalize various OMOMO dump shapes into (name, frame_dict) list."""
    seqs: list[tuple[str, dict]] = []
    if obj is None:
        return seqs
    if isinstance(obj, dict):
        pose_keys = (
            "poses",
            "pose",
            "body_pose",
            "smpl_poses",
            "pose_body",
            "root_orient",
            "betas",
        )
        # Single-sequence dump
        if any(x in obj for x in ("pose_body", "poses", "body_pose", "pose")):
            seqs.append((str(obj.get("seq_name", default_name)), obj))
            return seqs
        # Multi-sequence OMOMO corpus: {seq_name: {pose_body, root_orient, trans, ...}}
        for k, v in obj.items():
            if isinstance(v, dict) and any(x in v for x in pose_keys):
                seqs.append((str(v.get("seq_name", k)), v))
            elif isinstance(v, (list, tuple)) and v and isinstance(v[0], dict):
                seqs.append((f"{k}_frames", {"frames": list(v)}))
            elif hasattr(v, "shape") and hasattr(v, "ndim"):
                arr = np.asarray(v)
                if arr.ndim >= 2 and arr.shape[0] >= 2 and arr.shape[-1] in (3, 63, 66, 72, 156, 165):
                    seqs.append((str(k), {"poses": arr.reshape(arr.shape[0], -1)}))
    return seqs


def _poses_array(seq: dict) -> np.ndarray | None:
    """Return [T, D] pose rows. Prefers OMOMO root_orient(3)+pose_body(63)=66."""
    if "root_orient" in seq and "pose_body" in seq:
        root = np.asarray(seq["root_orient"], dtype=np.float64)
        body = np.asarray(seq["pose_body"], dtype=np.float64)
        if root.ndim == 3:
            root = root.reshape(root.shape[0], -1)
        if body.ndim == 3:
            body = body.reshape(body.shape[0], -1)
        if root.ndim == 2 and body.ndim == 2 and root.shape[0] == body.shape[0]:
            return np.concatenate([root[:, :3], body[:, :63]], axis=1)
    for key in ("poses", "pose", "smpl_poses", "body_pose", "pose_body"):
        if key in seq:
            arr = np.asarray(seq[key])
            if arr.ndim == 2 and arr.shape[0] >= 2:
                return arr
            if arr.ndim == 3:
                return arr.reshape(arr.shape[0], -1)
    if "frames" in seq and isinstance(seq["frames"], (list, tuple)):
        rows = []
        for fr in seq["frames"]:
            if not isinstance(fr, dict):
                continue
            for key in ("poses", "pose", "body_pose"):
                if key in fr:
                    rows.append(np.asarray(fr[key]).reshape(-1))
                    break
        if rows:
            return np.stack(rows, axis=0)
    return None


def _transl_array(seq: dict, n: int) -> np.ndarray:
    for key in ("trans", "transl", "root_trans", "translation"):
        if key in seq:
            arr = np.asarray(seq[key], dtype=np.float64)
            if arr.ndim == 2 and arr.shape[0] >= n:
                return arr[:n]
    return np.zeros((n, 3), dtype=np.float64)


def export_omomo_frame_objs(
    smplx_model: Path,
    omomo_raw: Path,
    out_dir: Path,
    *,
    num_frames: int = 25,
    sequence_index: int = 0,
    room_xy: tuple[float, float] = (5.0, 6.0),
    target_height: float = 1.70,
) -> dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    info: dict[str, Any] = {
        "smplx_model": str(smplx_model),
        "omomo_raw": str(omomo_raw),
        "out_dir": str(out_dir),
        "num_frames": num_frames,
        "sequence_index": sequence_index,
        "mode": None,
        "ok": False,
    }

    sources = _discover_omomo_sources(Path(omomo_raw))
    info["n_sources"] = len(sources)
    info["sources_head"] = [str(p) for p in sources[:8]]

    # 1) Prefer AMASS-like npz with poses
    for src in sources:
        if src.suffix.lower() != ".npz":
            continue
        try:
            data = np.load(str(src), allow_pickle=True)
            keys = list(data.keys())
            poses = None
            for k in ("poses", "pose_body", "body_pose", "poses_body"):
                if k in data:
                    poses = np.asarray(data[k])
                    break
            if poses is None:
                continue
            if poses.ndim == 3:
                poses = poses.reshape(poses.shape[0], -1)
            n = min(num_frames, int(poses.shape[0]))
            transl = np.zeros((n, 3))
            for k in ("trans", "transl", "root_trans"):
                if k in data:
                    transl = np.asarray(data[k], dtype=np.float64)[:n]
                    break
            return _export_with_smplx(
                smplx_model,
                out_dir,
                poses[:n],
                transl,
                room_xy=room_xy,
                target_height=target_height,
                info=info,
                mode=f"npz:{src.name}",
            )
        except Exception as e:
            info.setdefault("npz_errors", []).append(f"{src.name}: {e}")

    # 2) Joblib / pickle OMOMO dumps (prefer smaller test_*_seq_*.p)
    p_sources = [s for s in sources if s.suffix.lower() in {".p", ".pkl", ".pickle"}]
    # Prefer seq dumps over window dumps; prefer test over train for RAM
    def _p_rank(p: Path) -> tuple:
        n = p.name.lower()
        return (
            0 if "seq" in n else 1,
            0 if "test" in n else 1,
            p.stat().st_size,
        )

    p_sources = sorted(p_sources, key=_p_rank)
    info["n_p_sources"] = len(p_sources)
    info["p_sources_ordered"] = [p.name for p in p_sources[:6]]
    for src in p_sources:
        obj = _try_joblib_load(src)
        if obj is None:
            info.setdefault("load_errors", []).append(f"failed:{src.name}")
            continue
        seqs = _sequences_from_obj(obj, default_name=src.stem)
        info["n_seqs_in_dump"] = len(seqs)
        info["picked_source"] = str(src)
        if not seqs:
            info["load_type"] = type(obj).__name__
            continue
        # Prefer locomotion-heavy names so people walk/articulate visibly.
        def _seq_rank(item: tuple[str, dict]) -> tuple:
            n = item[0].lower()
            loco = any(k in n for k in ("walk", "run", "jog", "step", "move", "locom"))
            manip = any(k in n for k in ("table", "trash", "manip", "sit", "lie", "floor"))
            return (0 if loco else 1, 1 if manip else 0, n)

        ranked = sorted(seqs, key=_seq_rank)
        name, seq = ranked[sequence_index % len(ranked)]
        info["sequence_name"] = name
        info["sequence_pick"] = "loco_prefer"
        # If the dump is manip-only (common for OMOMO test_*_manip_*), fall through
        # to the synthetic walk so people stay upright and clearly locomote.
        if any(k in name.lower() for k in ("table", "trash", "manip", "chair", "box", "floor")):
            info["skip_manip_for_walk"] = name
            continue
        poses = _poses_array(seq)
        if poses is None:
            info["pose_keys"] = list(seq.keys())[:40] if isinstance(seq, dict) else []
            continue
        n = min(num_frames, int(poses.shape[0]))
        transl = _transl_array(seq, n)
        try:
            return _export_with_smplx(
                smplx_model,
                out_dir,
                poses[:n],
                transl,
                room_xy=room_xy,
                target_height=target_height,
                info=info,
                mode=f"omomo_dump:{src.name}:{name}",
            )
        except Exception as e:
            info["omomo_export_error"] = str(e)
            # try next dump file
            continue

    # 3) Fallback: animated SMPL-X walk (better than static mannequin)
    info["fallback"] = "smplx_frames.export_smplx_frame_objs"
    fb = export_smplx_frame_objs(
        smplx_model,
        out_dir,
        num_frames=num_frames,
        room_xy=room_xy,
        target_height=target_height,
    )
    info.update({k: fb.get(k) for k in ("ok", "mode", "paths", "smplx_torch_error")})
    info["mode"] = f"fallback_{fb.get('mode')}"
    (out_dir / "export_meta.json").write_text(json.dumps(info, indent=2, default=str))
    return info


def _ensure_smplx_layout(smplx_model: Path) -> Path:
    """smplx.create expects <root>/smplx/SMPLX_NEUTRAL.npz."""
    smplx_model = Path(smplx_model)
    root = smplx_model.parent
    nested = root / "smplx"
    nested.mkdir(parents=True, exist_ok=True)
    target = nested / "SMPLX_NEUTRAL.npz"
    if not target.exists():
        try:
            target.symlink_to(smplx_model.resolve())
        except Exception:
            import shutil

            shutil.copy2(smplx_model, target)
    # Also accept 2020 filename as the source
    return root


def _export_with_smplx(
    smplx_model: Path,
    out_dir: Path,
    poses: np.ndarray,
    transl: np.ndarray,
    *,
    room_xy: tuple[float, float],
    target_height: float,
    info: dict,
    mode: str,
) -> dict:
    import torch
    import smplx

    model_folder = _ensure_smplx_layout(Path(smplx_model))
    body = smplx.create(
        str(model_folder),
        model_type="smplx",
        gender="neutral",
        use_face_contour=False,
        num_betas=10,
        ext="npz",
    )
    faces = body.faces.astype(np.int64)
    n = int(poses.shape[0])
    cx, cy = room_xy
    paths = []
    # OMOMO / AMASS poses are often 156-D (SMPL-H) or 165-D / 72-D. Map into SMPL-X.
    # Transl is Y-up (x, y_up, z); room motion uses Z-up XY = (x, -z).
    # Scale/height from frame 0 only — per-frame _place_standing rescales crouches away.
    fixed_scale: float | None = None
    tr0_yup: np.ndarray | None = None
    for t in range(n):
        row = poses[t].astype(np.float32).reshape(-1)
        global_orient = torch.zeros(1, 3)
        body_pose = torch.zeros(1, 63)
        if row.size >= 3:
            global_orient[0] = torch.from_numpy(row[0:3])
        if row.size >= 66:  # 3 + 21*3
            body_pose[0] = torch.from_numpy(row[3:66])
        elif row.size >= 72:  # SMPL 24*3
            body_pose[0, :63] = torch.from_numpy(row[3:66])
        elif row.size == 63:
            body_pose[0] = torch.from_numpy(row)
        tr = np.asarray(transl[t], dtype=np.float64).reshape(3)
        out = body(
            body_pose=body_pose,
            global_orient=global_orient,
            transl=torch.zeros(1, 3),
            return_verts=True,
        )
        verts = _to_zup(out.vertices[0].detach().cpu().numpy())
        if t == 0:
            tr0_yup = tr.copy()
            h0 = float(verts[:, 2].max() - verts[:, 2].min())
            fixed_scale = float(target_height) / max(h0, 1e-6)
            info["_tr0"] = tr0_yup.tolist()
            info["_scale"] = fixed_scale
        assert fixed_scale is not None and tr0_yup is not None
        verts = verts * fixed_scale
        # Center this pose's AABB at origin (pose COM only); walk comes from transl.
        verts[:, 0] -= 0.5 * (verts[:, 0].min() + verts[:, 0].max())
        verts[:, 1] -= 0.5 * (verts[:, 1].min() + verts[:, 1].max())
        verts[:, 2] -= verts[:, 2].min()
        rel_zup = _to_zup((tr - tr0_yup).reshape(1, 3))[0]
        unit = 0.01 if float(np.linalg.norm(tr0_yup)) > 5.0 else 1.0
        mx = float(np.clip(rel_zup[0] * unit * 1.8, -2.4, 2.4))
        my = float(np.clip(rel_zup[1] * unit * 1.8, -2.4, 2.4))
        # Visible lateral motion for near-static manipulation sequences
        if abs(mx) < 0.05 and abs(my) < 0.05:
            ang = 2 * math.pi * t / max(n - 1, 1)
            mx = 1.1 * math.cos(ang)
            my = 0.85 * math.sin(ang)
        verts[:, 0] += cx + mx
        verts[:, 1] += cy + my
        dst = out_dir / f"frame_{t:04d}.obj"
        _write_obj(dst, verts, faces)
        paths.append(str(dst))

    info["mode"] = mode
    info["paths"] = paths
    info["ok"] = True
    info["n_exported"] = len(paths)
    (out_dir / "export_meta.json").write_text(json.dumps(info, indent=2, default=str))
    return info
