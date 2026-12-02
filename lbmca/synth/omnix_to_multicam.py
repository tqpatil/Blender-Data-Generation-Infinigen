"""Converter stub: OmniX Data-Engine SEQUENCE_* layout → MultiCam pack.

OmniX render_output layout (from upstream README):
  SEQUENCE_XXXXXXXX/
    images/          # EXR frames (multi-cam interleaved or per-cam — probe JSON)
    sequence_*.json  # camera trajectory metadata
    vertex_data/
    faces.bin

This stub normalizes whatever camera poses we can parse into MultiCam
camera_extrinsics.json + per-cam mp4s. It is intentionally defensive: if the
UE render never lands on Modal, the stub still documents the contract.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from lbmca.synth.multicam_pack import pack_scene, write_extrinsics_json


def load_omnix_sequence_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def poses_from_omnix_json(meta: dict[str, Any]) -> dict[str, np.ndarray] | None:
    """Best-effort extract cam -> (T,4,4) from OmniX sequence JSON.

    Upstream schema varies; we accept several common key patterns.
    """
    # Pattern A: cameras[cam_id].poses[t] = 4x4
    if "cameras" in meta and isinstance(meta["cameras"], dict):
        out = {}
        for i, (cid, cdata) in enumerate(sorted(meta["cameras"].items())):
            poses = cdata.get("poses") or cdata.get("c2w") or cdata.get("extrinsics")
            if poses is None:
                continue
            arr = np.asarray(poses, dtype=np.float64)
            if arr.ndim == 3 and arr.shape[-2:] == (4, 4):
                name = cid if str(cid).startswith("cam") else f"cam{i+1:02d}"
                out[name] = arr
        if out:
            return out

    # Pattern B: camera_trajectory list of {camera_id, frame, matrix}
    if "camera_trajectory" in meta:
        buckets: dict[str, list] = {}
        for row in meta["camera_trajectory"]:
            cid = str(row.get("camera_id", row.get("cam", 0)))
            mat = np.asarray(row["matrix"], dtype=np.float64).reshape(4, 4)
            buckets.setdefault(cid, []).append((int(row.get("frame", len(buckets[cid]))), mat))
        out = {}
        for i, (cid, items) in enumerate(sorted(buckets.items(), key=lambda kv: kv[0])):
            items = sorted(items, key=lambda x: x[0])
            name = f"cam{i+1:02d}"
            out[name] = np.stack([m for _, m in items], axis=0)
        if out:
            return out

    # Pattern C: OmniX construct anno — camera_position[cam][t]=xyz, rotation[cam][t]=pyr degrees
    if "camera_position" in meta and "rotation" in meta:
        pos = meta["camera_position"]
        rot = meta["rotation"]
        if (
            isinstance(pos, list)
            and isinstance(rot, list)
            and pos
            and isinstance(pos[0], list)
            and pos[0]
            and isinstance(pos[0][0], (list, tuple))
        ):
            out = {}
            n_cams = min(len(pos), len(rot))
            for i in range(n_cams):
                T = len(pos[i])
                mats = []
                for t in range(T):
                    mats.append(_c2w_from_ue_pos_rot(pos[i][t], rot[i][t]))
                out[f"cam{i+1:02d}"] = np.stack(mats, axis=0)
            if out:
                return out
    return None


def _c2w_from_ue_pos_rot(pos_xyz, rot_pyr) -> np.ndarray:
    """Build a 4x4 camera-to-world from UE location + rotator (pitch, yaw, roll deg)."""
    x, y, z = [float(v) for v in pos_xyz]
    pitch, yaw, roll = [np.deg2rad(float(v)) for v in rot_pyr]
    # UE rotator: Yaw around Z, Pitch around Y, Roll around X (approximate composition)
    cy, sy = np.cos(yaw), np.sin(yaw)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cr, sr = np.cos(roll), np.sin(roll)
    # R = Rz(yaw) @ Ry(pitch) @ Rx(roll)
    R = np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float64,
    )
    M = np.eye(4, dtype=np.float64)
    M[:3, :3] = R
    M[:3, 3] = (x, y, z)
    return M


def convert_sequence(
    sequence_dir: Path,
    out_scene: Path,
    *,
    fps: int = 24,
    max_cams: int = 10,
) -> dict[str, Any]:
    sequence_dir = Path(sequence_dir)
    jsons = sorted(sequence_dir.glob("sequence_*.json")) + sorted(
        sequence_dir.glob("*.json")
    )
    if not jsons:
        return {
            "ok": False,
            "error": f"No sequence JSON under {sequence_dir}",
            "hint": "Run UE Data-Engine-OmniX render_single_scene.sh first",
        }
    meta = load_omnix_sequence_json(jsons[0])
    poses = poses_from_omnix_json(meta)
    report: dict[str, Any] = {
        "sequence_dir": str(sequence_dir),
        "json": str(jsons[0]),
        "keys": list(meta.keys())[:50],
    }
    if poses is None:
        report.update(
            {
                "ok": False,
                "error": "Could not parse camera poses from OmniX JSON",
                "meta_preview": {k: type(v).__name__ for k, v in list(meta.items())[:20]},
            }
        )
        out_scene.mkdir(parents=True, exist_ok=True)
        (out_scene / "omnix_convert_report.json").write_text(json.dumps(report, indent=2))
        return report

    # Keep first max_cams
    cam_ids = sorted(poses.keys(), key=lambda k: int(k.replace("cam", "")))[:max_cams]
    poses = {c: poses[c] for c in cam_ids}

    # Frames: expect images/ with EXRs — conversion to PNG/mp4 left to ffmpeg after
    # a separate EXR→PNG step; if PNG folders camXX/ exist, pack them.
    frame_roots = {}
    img_root = sequence_dir / "images"
    for cam in cam_ids:
        cand = sequence_dir / "frames" / cam
        if cand.is_dir():
            frame_roots[cam] = cand
    if len(frame_roots) == len(cam_ids):
        packed = pack_scene(
            out_scene,
            poses,
            frame_roots,
            meta={"track": "omnix", "source_json": str(jsons[0])},
            fps=fps,
        )
        report.update({"ok": True, "packed": packed})
        return report

    # Poses-only export
    write_extrinsics_json(out_scene / "cameras" / "camera_extrinsics.json", poses)
    report.update(
        {
            "ok": True,
            "poses_only": True,
            "cams": cam_ids,
            "num_frames": int(min(p.shape[0] for p in poses.values())),
            "note": "Wrote extrinsics; RGB videos require EXR→PNG per camera after UE render",
            "images_dir": str(img_root),
        }
    )
    (out_scene / "omnix_convert_report.json").write_text(json.dumps(report, indent=2, default=str))
    return report
