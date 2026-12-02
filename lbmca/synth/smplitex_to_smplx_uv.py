"""SMPLitex → SMPL-X UV albedo adaptation.

SMPLitex ships photographic SMPL-layout clothing atlases (face/torso/limbs islands).
SMPL-X UV is a close superset of that layout, so we use the SMPLitex atlas directly
(resized) and only paint skin into SMPL-X-only islands (extra face/hand detail) that
are empty in the source.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

SKIN_PARTS = {
    "head",
    "neck",
    "leftHand",
    "rightHand",
    "leftHandIndex1",
    "rightHandIndex1",
    "leftEye",
    "rightEye",
    "eyeballs",
    "leftFoot",
    "rightFoot",
    "leftToeBase",
    "rightToeBase",
}
SKIN_RGB = np.array([210, 170, 140], dtype=np.float32)


def _load_uv(root: Path):
    cache = root / "models/smplx_uv/smplx_uv_cache.npz"
    if not cache.exists():
        raise FileNotFoundError(cache)
    data = np.load(cache)
    seg = json.loads((root / "models/smplx_uv/smplx_vert_segmentation.json").read_text())
    n = int(data["v_template"].shape[0])
    vert_part = [""] * n
    for part, idxs in seg.items():
        for i in idxs:
            ii = int(i)
            if 0 <= ii < n:
                vert_part[ii] = part
    return data["vt"], data["f"], data["ft"], vert_part


def _part_mask(size, vt, faces_v, faces_vt, vert_part, part_set):
    img = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(img)
    for (i0, i1, i2), (t0, t1, t2) in zip(faces_v, faces_vt):
        parts = {vert_part[int(i0)], vert_part[int(i1)], vert_part[int(i2)]}
        if parts & part_set:
            uvs = vt[[t0, t1, t2]]
            pts = [(float(u * (size - 1)), float((1.0 - v) * (size - 1))) for u, v in uvs]
            draw.polygon(pts, fill=255)
    return np.array(img)


def _is_near_white(rgb: np.ndarray, thr: float = 245.0) -> np.ndarray:
    return (rgb[..., 0] > thr) & (rgb[..., 1] > thr) & (rgb[..., 2] > thr)


def adapt_one(size, cloth_img, skin_m, all_body):
    """Resize SMPLitex atlas onto SMPL-X UV; fill empty body/skin holes only."""
    src = Image.fromarray(cloth_img.astype(np.uint8)).resize((size, size), Image.LANCZOS)
    atlas = np.array(src, dtype=np.float32)

    # Background / holes in source → skin on skin islands, soft gray elsewhere on body
    empty = _is_near_white(atlas)
    body = all_body > 0
    skin = skin_m > 0
    fill_skin = empty & skin
    fill_body = empty & body & ~skin
    atlas[fill_skin] = SKIN_RGB
    atlas[fill_body] = np.array([185.0, 175.0, 165.0], dtype=np.float32)

    # Soften UV island edges slightly
    edge = Image.fromarray(all_body).filter(ImageFilter.FIND_EDGES)
    edge = np.array(edge.filter(ImageFilter.GaussianBlur(1.5)), dtype=np.float32) / 255.0
    atlas = atlas * (1.0 - 0.12 * edge[..., None])
    out = Image.fromarray(np.clip(atlas, 0, 255).astype(np.uint8))
    return out.filter(ImageFilter.GaussianBlur(radius=0.4))


def run(root: Path, size: int = 1024) -> Path:
    root = Path(root)
    vt, faces_v, faces_vt, vert_part = _load_uv(root)
    skin_m = _part_mask(size, vt, faces_v, faces_vt, vert_part, SKIN_PARTS)
    all_body = _part_mask(size, vt, faces_v, faces_vt, vert_part, set(p for p in vert_part if p))
    tex_dir = root / "models/smplitex/textures"
    out_dir = root / "models/smplitex/smplx_adapted"
    out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(tex_dir.glob("SMPLitex-texture-*.png"))
    if not files:
        raise FileNotFoundError(f"No SMPLitex textures in {tex_dir}")
    for i, tp in enumerate(files):
        cloth = np.array(Image.open(tp).convert("RGB"), dtype=np.float32)
        adapt_one(size, cloth, skin_m, all_body).save(out_dir / f"actor_{i:02d}.png", optimize=True)
        print(f"[smplitex] wrote actor_{i:02d}.png from {tp.name}", flush=True)
    meta = {
        "source": "SMPLitex",
        "uv": "models/smplx_uv/smplx_uv.obj",
        "n": len(files),
        "size": size,
        "method": "direct_smpl_layout_passthrough",
        "note": "SMPLitex photographic atlases resized onto SMPL-X UV; no fabric tiling",
        "url": "https://dancasas.github.io/projects/SMPLitex/SMPLitex-dataset.html",
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    return out_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--size", type=int, default=1024)
    args = ap.parse_args()
    print(run(args.root, args.size))


if __name__ == "__main__":
    main()
