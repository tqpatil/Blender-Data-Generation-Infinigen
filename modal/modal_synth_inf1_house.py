"""Budget-safe Inf1 whole-house auto pilot: generate (if missing) → tour+render → download.

  modal run modal/modal_synth_inf1_house.py --seed 300 --frames 12 --res 512 --samples 32
"""

from __future__ import annotations

import json
import shutil
import subprocess
import time
from pathlib import Path

import modal

VOLUME_NAME = "temp-data-volume"
VOLUME_MOUNT = "/mnt/temp-data-volume"
LBMCA_ROOT = f"{VOLUME_MOUNT}/LBMCA"
SYNTH_ROOT = f"{LBMCA_ROOT}/data/SyntheticLB"
REMOTE_LBMCA = "/workspace/LBMCA"
PROJECT_DIR = Path(__file__).resolve().parent.parent
SCENES_ROOT = f"{LBMCA_ROOT}/models/infinigen/scenes_v1"
INDOORS_REPO = f"{LBMCA_ROOT}/models/infinigen/repo_indoors_stable"
NATURE_REPO = f"{LBMCA_ROOT}/models/infinigen/repo_nature_stable"
INDOORS_VENV = f"{LBMCA_ROOT}/models/infinigen/.venv_indoors1"
BLENDER_VERSION = "4.2.8"
IDLE = 45
A10_USD_PER_HR = 1.10
# Modal CPU ~$0.147/core-hr; single-scene indoor gen uses 4 cores (~$0.59/hr)
CPU_USD_PER_HR = 0.588
GEN_CPU_DEFAULT = 4
GEN_MEM_MB = 15360  # ~15 GiB — matches proven batch16 worker
GEN_TIMEOUT_TERRAIN_SEC = 60 * 80  # hard budget brake (doubled for scale)
GEN_TIMEOUT_INDOOR_SEC = 60 * 110
GEN_TIMEOUT_BATCH_SEC = 60 * 80
CPU_PER_SCENE = 4
MAX_CONCURRENT_PER_INSTANCE = 16
CPUS_PER_INSTANCE = 64
JOBS_PER_GPU = 1

app = modal.App("lbmca-synth-inf1-house")
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=False)

url = (
    f"https://download.blender.org/release/Blender4.2/"
    f"blender-{BLENDER_VERSION}-linux-x64.tar.xz"
)

# Lightweight CPU image for Inf1 generation (reuses volume venv/repo).
gen_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install(
        "git",
        "ca-certificates",
        "libgl1",
        "libglib2.0-0",
        "libgomp1",
        "libx11-6",
        "libxi6",
        "libxxf86vm1",
        "libxfixes3",
        "libxkbcommon0",
        "libsm6",
        "libxrender1",
        "libxext6",
        "libegl1",
    )
)

render_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install(
        "wget",
        "xz-utils",
        "ffmpeg",
        "libx11-6",
        "libxxf86vm1",
        "libxfixes3",
        "libxi6",
        "libxkbcommon0",
        "libgl1",
        "libegl1",
        "libsm6",
        "libxrender1",
        "libxext6",
        "ca-certificates",
    )
    .run_commands(
        f"set -e; wget -q -O /tmp/blender.tar.xz {url}; "
        f"tar -xJf /tmp/blender.tar.xz -C /opt; "
        f"ln -sfn /opt/blender-{BLENDER_VERSION}-linux-x64 /opt/blender; "
        f"ln -sfn /opt/blender/blender /usr/local/bin/blender; "
        f"rm -f /tmp/blender.tar.xz",
    )
    .pip_install("numpy", "scipy", "pillow", "imageio", "imageio-ffmpeg", "wandb")
    .add_local_dir(
        str(PROJECT_DIR / "lbmca"),
        remote_path=f"{REMOTE_LBMCA}/lbmca",
        ignore=["**/__pycache__", "**/*.pyc"],
    )
    .add_local_dir(
        str(PROJECT_DIR / "configs"),
        remote_path=f"{REMOTE_LBMCA}/configs",
    )
    .add_local_dir(
        str(PROJECT_DIR / "tools"),
        remote_path=f"{REMOTE_LBMCA}/tools",
        ignore=["**/__pycache__", "**/*.pyc"],
    )
    .add_local_dir(
        str(PROJECT_DIR / "models" / "mixamo" / "realistic"),
        remote_path=f"{REMOTE_LBMCA}/models/mixamo/realistic",
    )
)


def _write_text_if_changed(path: Path, content: str) -> bool:
    """Write only when content differs — avoids volume churn on shared Inf1 repo stubs."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file():
        try:
            if path.read_text() == content:
                return False
        except OSError:
            pass
    path.write_text(content)
    return True


def _pin_blas_threads(n_cpu: int) -> int:
    import os

    n_cpu = max(1, int(n_cpu))
    for key in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[key] = str(n_cpu)
    return n_cpu


def _solve_max_rooms(seed: int, max_rooms: int | None) -> int:
    """Room count: legacy 3 when max_rooms is None; else uniform in [2, hi], hi≤8."""
    import random as _random

    rng = _random.Random(int(seed) + 17)
    if max_rooms is None:
        return 3
    hi = max(2, min(int(max_rooms), 8))
    return rng.randint(2, hi)


def _indoor_compose_overrides(n_rooms: int) -> list[str]:
    return [
        "compose_indoors.terrain_enabled=False",
        "compose_indoors.animate_cameras_enabled=False",
        "compose_indoors.floating_objs_enabled=False",
        f"restrict_solving.solve_max_rooms={n_rooms}",
    ]


def _patch_indoors_ocmesher_stub() -> None:
    """OcMesher stub + Terrain fallback for indoor-only (terrain_enabled=False)."""
    repo = Path(INDOORS_REPO)
    oc_root = repo / "infinigen" / "OcMesher"
    oc = oc_root / "ocmesher"
    oc_root.mkdir(parents=True, exist_ok=True)
    oc.mkdir(parents=True, exist_ok=True)
    _write_text_if_changed(oc_root / "__init__.py", '"""OcMesher stub package."""\n')
    _write_text_if_changed(
        oc / "__init__.py",
        '''"""Minimal OcMesher stub for indoor-only generation without terrain build."""

__version__ = "2.0"

class OcMesher:
    def __init__(self, *args, **kwargs):
        pass

    def __call__(self, *args, **kwargs):
        return None
''',
    )
    terr_init = repo / "infinigen" / "terrain" / "__init__.py"
    _write_text_if_changed(
        terr_init,
        '''"""Terrain stub for indoor-only Infinigen 1.0 runs (terrain_enabled=False)."""
import logging

try:
    from .core import Terrain, hidden_in_viewport  # type: ignore
except Exception as e:
    import gin

    logging.warning("Terrain core unavailable (%s); using stub", e)
    hidden_in_viewport = []

    @gin.configurable
    class Terrain:
        def __init__(self, *args, **kwargs):
            pass

        def coarse_terrain(self):
            return None

        def fine_terrain(self, *args, **kwargs):
            return None

        def build_terrain_bvh_and_attrs(self, *args, **kwargs):
            return None

    @gin.configurable
    def build_terrain_bvh_and_attrs(*args, **kwargs):
        return None
''',
    )
    terr = repo / "infinigen" / "terrain" / "core.py"
    if terr.exists():
        txt = terr.read_text()
        if "ocmesher_version_expected" in txt and "LB_SKIP_OCMESHER_VERSION" not in txt:
            txt = txt.replace(
                "if ocmesher_version != ocmesher_version_expected:",
                "if False and ocmesher_version != ocmesher_version_expected:  # LB_SKIP_OCMESHER_VERSION",
                1,
            )
            terr.write_text(txt)


def _prepare_real_terrain_stack() -> dict:
    """Restore real OcMesher + terrain __init__ from nature repo (needed for outdoor)."""
    indoors = Path(INDOORS_REPO) / "infinigen"
    nature = Path(NATURE_REPO) / "infinigen"
    info: dict = {"ok": False}
    nat_oc = nature / "OcMesher"
    ind_oc = indoors / "OcMesher"
    if not nat_oc.exists() or not (nat_oc / "ocmesher" / "lib" / "core.so").exists():
        info["error"] = f"missing compiled OcMesher at {nat_oc}"
        return info
    if ind_oc.exists():
        shutil.rmtree(ind_oc)
    shutil.copytree(
        nat_oc,
        ind_oc,
        ignore=shutil.ignore_patterns(".git", ".github", "__pycache__"),
    )
    # Indoors terrain.core imports ocmesher.__version__ (nature package omits it)
    oc_pkg = ind_oc / "ocmesher" / "__init__.py"
    if oc_pkg.exists():
        otxt = oc_pkg.read_text()
        if "__version__" not in otxt:
            oc_pkg.write_text(otxt.rstrip() + '\n\n__version__ = "2.0"\n')
    # Real terrain package entry (indoors currently has a stub __init__)
    src_init = nature / "terrain" / "__init__.py"
    dst_init = indoors / "terrain" / "__init__.py"
    if src_init.exists() and dst_init.parent.exists():
        dst_init.write_text(src_init.read_text())
    # Compiled terrain .so libs live only under nature — indoors is source-only
    nat_lib = nature / "terrain" / "lib"
    ind_lib = indoors / "terrain" / "lib"
    if nat_lib.exists():
        if ind_lib.exists():
            shutil.rmtree(ind_lib)
        shutil.copytree(nat_lib, ind_lib, ignore=shutil.ignore_patterns("__pycache__"))
    water_so = ind_lib / "cpu" / "elements" / "waterbody.so"
    # Soften OcMesher version gate if present
    terr = indoors / "terrain" / "core.py"
    skipped_elem_ver = False
    if terr.exists():
        txt = terr.read_text()
        if "ocmesher_version_expected" in txt and "LB_SKIP_OCMESHER_VERSION" not in txt:
            txt = txt.replace(
                "if ocmesher_version != ocmesher_version_expected:",
                "if False and ocmesher_version != ocmesher_version_expected:  # LB_SKIP_OCMESHER_VERSION",
                1,
            )
        # Nature-built waterbody.so has init/call/cleanup but no get_version export
        # (that symbol lives in elements/core.cpp which the stock compile does not link).
        marker = "LB_SKIP_TERRAIN_ELEMENT_VERSION"
        if "dll.get_version" in txt and marker not in txt:
            old = (
                "        func = dll.get_version\n"
                "        func.argtypes = []\n"
                "        func.restype = c_int32\n"
                "        terrain_element_version = func()\n"
                "        assert terrain_element_version == 1\n"
            )
            new = (
                f"        # {marker}: nature .so lacks get_version\n"
                "        if hasattr(dll, 'get_version'):\n"
                "            func = dll.get_version\n"
                "            func.argtypes = []\n"
                "            func.restype = c_int32\n"
                "            terrain_element_version = func()\n"
                "            assert terrain_element_version == 1\n"
            )
            if old in txt:
                txt = txt.replace(old, new, 1)
                skipped_elem_ver = True
        terr.write_text(txt)
    info.update(
        {
            "ok": True,
            "ocmesher": str(ind_oc),
            "has_core_so": (ind_oc / "ocmesher" / "lib" / "core.so").exists(),
            "oc_version_patched": "__version__" in oc_pkg.read_text() if oc_pkg.exists() else False,
            "has_waterbody_so": water_so.exists(),
            "skipped_element_version": skipped_elem_ver,
            "terrain_init": dst_init.read_text()[:120] if dst_init.exists() else None,
        }
    )
    if not water_so.exists():
        info["ok"] = False
        info["error"] = f"missing terrain lib {water_so}"
        return info
    # Terrain LandTiles needs landlab (indoors venv may be indoor-only)
    py = Path(INDOORS_VENV) / "bin" / "python"
    pip = Path(INDOORS_VENV) / "bin" / "pip"
    if py.exists():
        chk = subprocess.run(
            [str(py), "-c", "import landlab"],
            capture_output=True,
            text=True,
        )
        info["landlab"] = chk.returncode == 0
        if chk.returncode != 0 and pip.exists():
            inst = subprocess.run(
                [str(pip), "install", "--no-cache-dir", "landlab==2.6.0", "setuptools<81"],
                capture_output=True,
                text=True,
            )
            info["landlab_install_rc"] = inst.returncode
            info["landlab"] = (
                subprocess.run(
                    [str(py), "-c", "import landlab"],
                    capture_output=True,
                ).returncode
                == 0
            )
        if not info.get("landlab"):
            info["ok"] = False
            info["error"] = "landlab unavailable in indoors venv"
            print(json.dumps({"prepare_terrain": info}), flush=True)
            return info
    print(json.dumps({"prepare_terrain": info}), flush=True)
    return info


def _run_indoors_coarse(
    seed: int,
    out: Path,
    gins: list[str],
    overrides: list[str],
    timeout_sec: int,
    *,
    with_terrain: bool = False,
    n_cpu: int | None = None,
) -> dict:
    """Run Inf1 coarse on local scratch, stream logs, copy blend+logs to volume `out`."""
    import os
    import signal

    if with_terrain:
        prep = _prepare_real_terrain_stack()
        if not prep.get("ok"):
            return {
                "rc": -2,
                "timed_out": False,
                "blends": [],
                "stderr_tail": str(prep.get("error")),
                "cmd": [],
                "prep": prep,
            }
    else:
        _patch_indoors_ocmesher_stub()
    py = Path(INDOORS_VENV) / "bin" / "python"
    if not py.exists():
        raise RuntimeError(f"Missing indoors venv: {py} — run modal_synth_infinigen1 deps first")

    n_threads = _pin_blas_threads(n_cpu if n_cpu is not None else GEN_CPU_DEFAULT)
    scratch_root = Path(f"/tmp/inf1_gen_{int(seed)}_{os.getpid()}")
    if scratch_root.exists():
        shutil.rmtree(scratch_root)
    scratch_coarse = scratch_root / "coarse"
    scratch_coarse.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / "coarse").mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["PYTHONPATH"] = INDOORS_REPO + ":" + env.get("PYTHONPATH", "")
    env["INFINIGEN_MINIMAL_INSTALL"] = "True"
    for key in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        env[key] = str(n_threads)

    cmd = [
        str(py),
        "-m",
        "infinigen_examples.generate_indoors",
        "--seed",
        str(seed),
        "--task",
        "coarse",
        "--output_folder",
        str(scratch_coarse),
        "-g",
        *gins,
        "-p",
        *overrides,
    ]
    stdout_path = scratch_root / "generate_stdout.log"
    stderr_path = scratch_root / "generate_stderr.log"
    timed_out = False
    rc = -1
    try:
        with open(stdout_path, "wb") as out_f, open(stderr_path, "wb") as err_f:
            proc = subprocess.Popen(
                cmd,
                cwd=INDOORS_REPO,
                env=env,
                stdout=out_f,
                stderr=err_f,
                start_new_session=True,
            )
            try:
                rc = proc.wait(timeout=timeout_sec)
            except subprocess.TimeoutExpired:
                timed_out = True
                rc = -9
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    try:
                        proc.kill()
                    except ProcessLookupError:
                        pass
                try:
                    proc.wait(timeout=60)
                except Exception:
                    pass
                with open(stderr_path, "ab") as err_f:
                    err_f.write(f"\nTimeoutExpired after {timeout_sec}s\n".encode())
    finally:
        # Persist logs + blends onto the volume once (no mid-run volume.commit).
        for name in ("generate_stdout.log", "generate_stderr.log"):
            src = scratch_root / name
            if src.is_file():
                shutil.copy2(src, out / name)
        if scratch_coarse.exists():
            dest_coarse = out / "coarse"
            if dest_coarse.exists():
                shutil.rmtree(dest_coarse)
            shutil.copytree(scratch_coarse, dest_coarse)
        try:
            shutil.rmtree(scratch_root, ignore_errors=True)
        except Exception:
            pass

    stderr = ""
    stderr_file = out / "generate_stderr.log"
    if stderr_file.is_file():
        try:
            stderr = stderr_file.read_text(errors="replace")
        except OSError:
            stderr = ""
    coarse = out / "coarse"
    blends = sorted(coarse.glob("**/*.blend")) if coarse.exists() else []
    return {
        "rc": rc,
        "timed_out": timed_out,
        "blends": [str(b) for b in blends],
        "stderr_tail": stderr[-1500:],
        "cmd": cmd,
        "n_cpu": n_threads,
        "scratch": True,
    }


def _cpu_usd_per_hr(n_cpu: int) -> float:
    # Modal ~$0.147 / core-hr
    return round(0.147 * max(1, int(n_cpu)), 4)


def _generate_indoor_whole_house(
    seed: int,
    *,
    max_rooms: int | None = 4,
    n_cpu: int = GEN_CPU_DEFAULT,
    force: bool = False,
    allow_skip: bool = True,
    timeout_sec: int = GEN_TIMEOUT_INDOOR_SEC,
    tag_prefix: str | None = None,
    allow_max2_fallback: bool = False,
    bench_label: bool = False,
) -> dict:
    """Shared indoor-only Inf1 coarse gen (single-scene + batch). No terrain."""
    t0 = time.time()
    n_cpu = _pin_blas_threads(n_cpu)
    if tag_prefix:
        tag = f"seed{seed}_WholeHouse_{tag_prefix}"
    else:
        tag = f"seed{seed}_WholeHouse"
    out = Path(SCENES_ROOT) / "indoors" / tag

    if allow_skip and not force:
        existing = sorted(out.glob("**/scene.blend")) if out.exists() else []
        if existing:
            meta = {
                "ok": True,
                "skipped": True,
                "blend": str(existing[0]),
                "seed": seed,
                "cpu": n_cpu,
                "with_terrain": False,
                "scene_tag": tag,
                "elapsed_sec": time.time() - t0,
                "approx_cost_usd": 0.0,
            }
            print(json.dumps(meta), flush=True)
            return meta

    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)

    n_rooms = _solve_max_rooms(seed, max_rooms)
    print(
        json.dumps(
            {
                "indoor_gen": True,
                "bench": "indoor_gen_only" if bench_label else None,
                "seed": seed,
                "solve_max_rooms": n_rooms,
                "cpu": n_cpu,
                "with_terrain": False,
                "scene_tag": tag,
                "timeout_sec": timeout_sec,
            }
        ),
        flush=True,
    )

    attempts: list[dict] = []
    primary = _run_indoors_coarse(
        seed,
        out,
        gins=["fast_solve.gin"],
        overrides=_indoor_compose_overrides(n_rooms),
        timeout_sec=timeout_sec,
        with_terrain=False,
        n_cpu=n_cpu,
    )
    label_prefix = tag_prefix or "primary"
    primary["label"] = f"{label_prefix}_max{n_rooms}"
    primary["solve_max_rooms"] = n_rooms
    attempts.append(primary)

    ok = primary["rc"] == 0 and bool(primary.get("blends"))
    if not ok and allow_max2_fallback and max_rooms is None:
        if out.exists():
            shutil.rmtree(out)
        out.mkdir(parents=True, exist_ok=True)
        fallback = _run_indoors_coarse(
            seed,
            out,
            gins=["fast_solve.gin"],
            overrides=_indoor_compose_overrides(2),
            timeout_sec=60 * 45,
            with_terrain=False,
            n_cpu=n_cpu,
        )
        fallback["label"] = "max2_fallback"
        fallback["solve_max_rooms"] = 2
        attempts.append(fallback)
        ok = fallback["rc"] == 0 and bool(fallback.get("blends"))

    blends = attempts[-1].get("blends") or []
    elapsed = time.time() - t0
    usd_hr = _cpu_usd_per_hr(n_cpu)
    meta: dict = {
        "ok": ok,
        "seed": seed,
        "cpu": n_cpu,
        "with_terrain": False,
        "solve_max_rooms": (attempts[-1].get("solve_max_rooms") if ok else n_rooms),
        "scene_tag": tag,
        "blend": blends[0] if blends else None,
        "elapsed_sec": elapsed,
        "elapsed_min": round(elapsed / 60.0, 2),
        "approx_cost_usd": round(elapsed / 3600.0 * usd_hr, 4),
        "usd_per_hr": usd_hr,
        "budget_note": f"CPU cap ~{timeout_sec // 60}min @ ~${usd_hr}/hr ({n_cpu} cores)",
        "rc": attempts[-1].get("rc"),
        "timed_out": attempts[-1].get("timed_out"),
        "attempts": [
            {
                "label": a["label"],
                "rc": a["rc"],
                "timed_out": a.get("timed_out"),
                "n_blends": len(a.get("blends") or []),
                "stderr_tail": (a.get("stderr_tail") or "")[-500:],
            }
            for a in attempts
        ],
        "stderr_tail": (attempts[-1].get("stderr_tail") or "")[-1200:],
    }
    if bench_label:
        meta["bench"] = "indoor_gen_only"
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    volume.commit()
    print(json.dumps(meta, indent=2)[:10000], flush=True)
    return meta


@app.function(
    image=gen_image,
    volumes={VOLUME_MOUNT: volume},
    timeout=60 * 130,
    memory=GEN_MEM_MB,
    cpu=GEN_CPU_DEFAULT,
    scaledown_window=IDLE,
)
def ensure_whole_house(
    seed: int = 300,
    with_terrain: bool = True,
    force: bool = False,
    max_rooms: int | None = None,
) -> dict:
    """Generate Inf1 whole house if missing; reuse when present.

    with_terrain=True writes seed{N}_WholeHouseTerrain (keeps indoor-only blend intact)
    and enables compose_indoors.terrain_enabled with a hard CPU time cap for budget.
    Indoor path shares _generate_indoor_whole_house with batch workers (4 CPU).
    """
    if not with_terrain:
        return _generate_indoor_whole_house(
            seed,
            max_rooms=max_rooms,
            n_cpu=GEN_CPU_DEFAULT,
            force=force,
            allow_skip=True,
            timeout_sec=GEN_TIMEOUT_INDOOR_SEC,
            tag_prefix=None,
            allow_max2_fallback=(max_rooms is None),
            bench_label=False,
        )

    t0 = time.time()
    n_cpu = _pin_blas_threads(GEN_CPU_DEFAULT)
    tag = f"seed{seed}_WholeHouseTerrain"
    out = Path(SCENES_ROOT) / "indoors" / tag
    existing = sorted(out.glob("**/scene.blend")) if out.exists() else []
    if existing and not force:
        meta = {
            "ok": True,
            "skipped": True,
            "blend": str(existing[0]),
            "seed": seed,
            "with_terrain": True,
            "cpu": n_cpu,
            "elapsed_sec": time.time() - t0,
            "approx_cost_usd": 0.0,
        }
        print(json.dumps(meta), flush=True)
        return meta

    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)

    n_rooms = _solve_max_rooms(seed, max_rooms)
    gen_timeout = GEN_TIMEOUT_TERRAIN_SEC
    # Do NOT use overhead.gin — it skips pose_cameras and breaks first-person coarse saves.
    # Budget: ONE attempt only when terrain is on (no max2 fallback — doubles spend).
    primary = _run_indoors_coarse(
        seed,
        out,
        gins=["fast_solve.gin"],
        overrides=[
            "compose_indoors.terrain_enabled=True",
            "compose_indoors.animate_cameras_enabled=False",
            "compose_indoors.floating_objs_enabled=False",
            f"restrict_solving.solve_max_rooms={n_rooms}",
        ],
        timeout_sec=gen_timeout,
        with_terrain=True,
        n_cpu=n_cpu,
    )
    primary["label"] = f"max{n_rooms}_terrain"
    primary["solve_max_rooms"] = n_rooms
    attempts = [primary]

    ok = primary["rc"] == 0 and bool(primary["blends"])
    blends = attempts[-1].get("blends") or []
    elapsed = time.time() - t0
    usd_hr = _cpu_usd_per_hr(n_cpu)
    meta = {
        "ok": ok,
        "seed": seed,
        "cpu": n_cpu,
        "with_terrain": True,
        "solve_max_rooms": n_rooms,
        "scene_tag": tag,
        "blend": blends[0] if blends else None,
        "elapsed_sec": elapsed,
        "approx_cost_usd": round(elapsed / 3600.0 * usd_hr, 4),
        "budget_note": f"CPU cap ~{gen_timeout // 60}min @ ~${usd_hr}/hr ({n_cpu} cores)",
        "attempts": [
            {
                "label": a["label"],
                "rc": a["rc"],
                "timed_out": a.get("timed_out"),
                "n_blends": len(a.get("blends") or []),
                "stderr_tail": (a.get("stderr_tail") or "")[-500:],
            }
            for a in attempts
        ],
        "stderr_tail": attempts[-1].get("stderr_tail", "")[-800:],
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    volume.commit()
    print(json.dumps(meta, indent=2)[:8000], flush=True)
    return meta


def _indoor_gen_only_once(
    seed: int,
    max_rooms: int = 4,
    n_cpu: int = GEN_CPU_DEFAULT,
    tag_prefix: str = "batch16",
) -> dict:
    """Geometry-only indoor Inf1 coarse gen (no terrain, no render)."""
    return _generate_indoor_whole_house(
        seed,
        max_rooms=max_rooms,
        n_cpu=n_cpu,
        force=True,
        allow_skip=False,
        timeout_sec=GEN_TIMEOUT_BATCH_SEC,
        tag_prefix=tag_prefix,
        allow_max2_fallback=False,
        bench_label=True,
    )


@app.function(
    image=gen_image,
    volumes={VOLUME_MOUNT: volume},
    timeout=60 * 45,
    memory=65536,
    cpu=64,
    scaledown_window=IDLE,
)
def bench_indoor_gen_64(
    seed: int = 401,
    max_rooms: int = 4,
) -> dict:
    """Geometry-only indoor Inf1 gen on 64 CPUs (no terrain, no render)."""
    return _indoor_gen_only_once(seed=seed, max_rooms=max_rooms, n_cpu=64, tag_prefix="bench64")


@app.function(
    image=gen_image,
    volumes={VOLUME_MOUNT: volume},
    timeout=GEN_TIMEOUT_BATCH_SEC + 60 * 20,
    memory=GEN_MEM_MB,
    cpu=GEN_CPU_DEFAULT,
    scaledown_window=IDLE,
    max_containers=MAX_CONCURRENT_PER_INSTANCE,
)
def indoor_gen_only_worker(
    seed: int,
    max_rooms: int = 4,
) -> dict:
    """One indoor coarse gen on 4 CPUs / ~15GB — mapped for concurrent batch runs."""
    return _indoor_gen_only_once(
        seed=seed,
        max_rooms=max_rooms,
        n_cpu=GEN_CPU_DEFAULT,
        tag_prefix="batch16",
        timeout_sec=GEN_TIMEOUT_BATCH_SEC,
    )


@app.function(
    image=render_image,
    gpu="A10",
    volumes={VOLUME_MOUNT: volume},
    timeout=60 * 55,
    memory=8192,
    cpu=2,
    scaledown_window=IDLE,
)
def render_house_tour(
    seed: int = 300,
    frames: int = 12,
    res: int = 512,
    samples: int = 32,
    video_fps: int = 6,
    actor_seed: int = 7,
    with_terrain: bool = False,
    engine: str = "CYCLES",
    scene_tag: str | None = None,
    planner: str = "new",
    num_trajectories: int = 1,
    planner_debug: bool = False,
    actor_locomotion: str = "auto",
    walk_speed_mps: float | None = None,
    max_actors: int = 4,
) -> dict:
    """BVH-safe Mixamo tour of WholeHouse blend; 1 cam, denser path for 15fps clips."""
    import os
    import sys
    import threading

    frames = max(2, min(int(frames), 240))
    res = max(256, min(int(res), 768))
    samples = max(4, min(int(samples), 64))
    engine = str(engine or "CYCLES").upper()
    if engine not in {"CYCLES", "EEVEE"}:
        engine = "CYCLES"

    t0 = time.time()
    for p in (LBMCA_ROOT, SYNTH_ROOT):
        os.makedirs(p, exist_ok=True)

    tags: list[str] = []
    if scene_tag:
        tags.append(str(scene_tag))
    if with_terrain:
        tags += [f"seed{seed}_WholeHouseTerrain", f"seed{seed}_WholeHouse"]
    else:
        tags += [
            f"seed{seed}_WholeHouse_batch16",
            f"seed{seed}_WholeHouse",
            f"seed{seed}_WholeHouseTerrain",
        ]
    # de-dupe preserve order
    seen = set()
    tags = [t for t in tags if not (t in seen or seen.add(t))]
    blend = None
    for tag in tags:
        cand = Path(SCENES_ROOT) / "indoors" / tag / "coarse" / "scene.blend"
        if cand.is_file():
            blend = cand
            break
        found = sorted(Path(SCENES_ROOT).glob(f"indoors/{tag}/**/*.blend"))
        if found:
            blend = found[0]
            break
    if blend is None:
        raise RuntimeError(f"No WholeHouse blend for seed={seed} tags={tags}")

    suffix = "terr" if "Terrain" in str(blend) else "house"
    eng_tag = "eevee" if engine == "EEVEE" else "cycles"
    work = Path(
        f"{SYNTH_ROOT}/_work/inf1_{suffix}_{eng_tag}_s{seed}_f{frames}_r{res}_s{samples}"
    )
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)

    mixamo_dir = Path(REMOTE_LBMCA) / "models/mixamo/realistic"
    script = Path(REMOTE_LBMCA) / "lbmca/synth/blender_inf1_house_tour.py"
    cmd = [
        "blender",
        "-b",
        "-P",
        str(script),
        "--",
        "--out",
        str(work),
        "--blend",
        str(blend),
        "--mixamo-dir",
        str(mixamo_dir),
        "--frames",
        str(frames),
        "--res",
        str(res),
        "--samples",
        str(samples),
        "--fps",
        str(video_fps),
        "--seed",
        str(actor_seed),
        "--max-actors",
        str(max(0, min(int(max_actors), 4))),
        "--max-per-room",
        "2",
        "--engine",
        engine,
        "--planner",
        str(planner),
        "--num-trajectories",
        str(max(1, int(num_trajectories))),
        "--actor-locomotion",
        str(actor_locomotion or "auto"),
    ]
    if walk_speed_mps is not None:
        cmd.extend(["--walk-speed-mps", str(float(walk_speed_mps))])
    if planner_debug:
        cmd.append("--planner-debug")
    if engine == "CYCLES":
        cmd.append("--denoise")
    print("[house-tour] running", " ".join(cmd), flush=True)
    log_path = work / "blender_live.log"
    stop = threading.Event()

    def _periodic():
        while not stop.wait(40.0):
            try:
                volume.commit()
                n = len(list(work.glob("frames/cam*/*.png")))
                print(f"[house-tour] checkpoint rgb={n}", flush=True)
            except Exception as e:
                print(f"[house-tour] checkpoint failed: {e}", flush=True)

    th = threading.Thread(target=_periodic, daemon=True)
    th.start()
    with open(log_path, "ab", buffering=0) as logf:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=1)
        assert proc.stdout is not None
        for raw in proc.stdout:
            logf.write(raw)
            line = raw.decode("utf-8", errors="replace").rstrip()
            if any(
                line.startswith(p)
                for p in (
                    "[render]",
                    "[place]",
                    "[aperture]",
                    "[house]",
                    "[planner]",
                    "[done]",
                    "[warn]",
                )
            ) or "Error" in line or "Traceback" in line:
                print(line, flush=True)
        rc = proc.wait()
    stop.set()
    th.join(timeout=5)
    volume.commit()

    log_tail = (
        log_path.read_bytes()[-14000:].decode("utf-8", errors="replace")
        if log_path.exists()
        else ""
    )
    if rc != 0 or ("Traceback" in log_tail and "[done]" not in log_tail):
        raise RuntimeError(f"house tour failed rc={rc}\n{log_tail[-8000:]}")
    if not (work / "frame_annotations.json").is_file():
        raise RuntimeError("missing frame_annotations.json")
    if not (work / "poses_c2w.json").is_file():
        raise RuntimeError("missing poses_c2w.json")
    annotations = json.loads((work / "frame_annotations.json").read_text())
    if len(annotations) != frames:
        raise RuntimeError(
            f"frame annotation contract failed: {len(annotations)} != {frames}"
        )
    if planner == "new":
        for required in ("planner_metadata.json", "validation_report.json", "actor_states.json"):
            if not (work / required).is_file():
                raise RuntimeError(f"missing new-planner artifact: {required}")
        validation = json.loads((work / "validation_report.json").read_text())
        if not validation.get("valid", False):
            raise RuntimeError(
                f"trajectory validation failed: {validation.get('issues', [])[:8]}"
            )
        planner_meta = json.loads((work / "planner_metadata.json").read_text())
        if planner_meta.get("pose_convention") != "opencv_c2w_x_right_y_down_z_forward":
            raise RuntimeError("planner pose convention contract failed")

    import numpy as np

    sys.path.insert(0, REMOTE_LBMCA)
    from lbmca.synth.multicam_pack import pack_scene

    poses_raw = json.loads((work / "poses_c2w.json").read_text())
    poses = {k: np.asarray(v, dtype=np.float64) for k, v in poses_raw.items()}
    if set(poses) != {"cam01"} or poses["cam01"].shape != (frames, 4, 4):
        raise RuntimeError(
            f"pose contract failed: { {key: value.shape for key, value in poses.items()} }"
        )
    frame_roots = {cam: work / "frames" / cam for cam in poses if (work / "frames" / cam).is_dir()}
    elapsed = time.time() - t0
    terr = "terr" if with_terrain or "Terrain" in str(blend) else "house"
    scene_id = f"inf1_{terr}_{eng_tag}_s{seed}_f{frames}_r{res}_s{samples}"
    scene_dir = Path(SYNTH_ROOT) / "inf1_house" / scene_id
    meta = {
        "track": "inf1_whole_house",
        "seed": seed,
        "blend": str(blend),
        "with_terrain": bool(with_terrain or "Terrain" in str(blend)),
        "engine": engine,
        "frames": frames,
        "res": res,
        "samples": samples,
        "n_cams": 1,
        "video_fps": video_fps,
        "duration_sec": round(frames / max(1, int(video_fps)), 2),
        "gpu": "A10",
        "cpu": 2,
        "memory_mb": 8192,
        "elapsed_sec": elapsed,
        "approx_cost_usd": elapsed / 3600.0 * A10_USD_PER_HR,
        "planner": planner,
        "pose_convention": "opencv_c2w_x_right_y_down_z_forward",
        "note": "Geometry-first collision-validated indoor Mixamo tour",
    }
    packed = pack_scene(scene_dir, poses, frame_roots, meta=meta, fps=int(video_fps))
    for name in (
        "render_meta.json",
        "rooms.json",
        "portals.json",
        "actors.json",
        "actor_tracks.json",
        "actor_states.json",
        "frame_annotations.json",
        "poses_c2w.json",
        "planner_metadata.json",
        "validation_report.json",
    ):
        if (work / name).exists():
            shutil.copy2(work / name, scene_dir / name)
    if planner_debug and (work / "planner_debug").is_dir():
        shutil.copytree(
            work / "planner_debug",
            scene_dir / "planner_debug",
            dirs_exist_ok=True,
        )
    gallery = Path(LBMCA_ROOT) / "outputs" / "photoreal_flythrough_v4" / scene_id
    if gallery.exists():
        shutil.rmtree(gallery)
    shutil.copytree(scene_dir, gallery, ignore=shutil.ignore_patterns("logs"))
    packed["gallery"] = str(gallery)
    packed["scene_id"] = scene_id
    packed["meta"] = meta
    packed["annotations"] = str(gallery / "frame_annotations.json")
    volume.commit()
    print(json.dumps({k: packed.get(k) for k in ("scene_id", "gallery", "meta")}, indent=2), flush=True)
    return packed


def _schedule_instances(total_cpus: int) -> list[int]:
    """Return per-instance concurrent worker caps (max 16 @ 4 CPU = 64)."""
    c = max(int(total_cpus), CPU_PER_SCENE)
    caps: list[int] = []
    full = c // CPUS_PER_INSTANCE
    rem = c % CPUS_PER_INSTANCE
    for _ in range(full):
        caps.append(MAX_CONCURRENT_PER_INSTANCE)
    if rem >= CPU_PER_SCENE:
        caps.append(min(MAX_CONCURRENT_PER_INSTANCE, rem // CPU_PER_SCENE))
    if not caps:
        caps.append(1)
    return caps


@app.local_entrypoint()
def main(
    seed: int = 300,
    frames: int = 12,
    res: int = 512,
    samples: int = 32,
    video_fps: int = 6,
    with_terrain: bool = True,
    force_generate: bool = False,
    skip_generate: bool = False,
    actor_seed: int = 7,
    gen_only: bool = False,
    bench_64cpu: bool = False,
    batch_16: bool = False,
    dual_render: bool = False,
    engine: str = "CYCLES",
    scene_tag: str = "",
    max_rooms: int = 4,
    planner: str = "new",
    num_trajectories: int = 1,
    planner_debug: bool = False,
    actor_locomotion: str = "auto",
    walk_speed_mps: float = -1.0,
    num_scenes: int = 0,
    cpus: int = 0,
    gpus: int = 0,
    base_seed: int = -1,
    max_actors: int = 4,
):
    frames = max(2, min(int(frames), 240))
    res = max(256, min(int(res), 768))
    samples = max(4, min(int(samples), 64))
    engine = str(engine or "CYCLES").upper()
    tag = scene_tag.strip() or None
    loco = (actor_locomotion or "auto").strip().lower()
    # Modal CLI has no Optional[float]; use -1 as "unset".
    walk_override = None if float(walk_speed_mps) < 0 else float(walk_speed_mps)
    n_scenes = max(0, int(num_scenes))
    total_cpus = max(0, int(cpus))
    total_gpus = max(0, int(gpus))
    start_seed = int(seed) if int(base_seed) < 0 else int(base_seed)

    print(
        json.dumps(
            {
                "pilot": "inf1_whole_house",
                "seed": seed,
                "frames": frames,
                "res": res,
                "samples": samples,
                "video_fps": video_fps,
                "with_terrain": with_terrain,
                "skip_generate": skip_generate,
                "gen_only": gen_only,
                "bench_64cpu": bench_64cpu,
                "batch_16": batch_16,
                "dual_render": dual_render,
                "engine": engine,
                "scene_tag": tag,
                "max_rooms": max_rooms,
                "planner": planner,
                "num_trajectories": num_trajectories,
                "planner_debug": planner_debug,
                "actor_locomotion": loco,
                "walk_speed_mps": walk_override,
                "num_scenes": n_scenes,
                "cpus": total_cpus,
                "gpus": total_gpus,
                "base_seed": start_seed,
                "cpu_per_scene": CPU_PER_SCENE,
                "max_concurrent": MAX_CONCURRENT_PER_INSTANCE,
            }
        )
    )

    # Scale Phase 1: multi-instance indoor gen
    if n_scenes > 0 and total_cpus > 0:
        import sys

        if str(PROJECT_DIR) not in sys.path:
            sys.path.insert(0, str(PROJECT_DIR))
        from lbmca.synth import wandb_run as wb  # noqa: E402

        seeds = list(range(start_seed, start_seed + n_scenes))
        caps = _schedule_instances(total_cpus)
        t0 = time.time()
        run = wb.init_run(
            config={
                "num_scenes": n_scenes,
                "cpus": total_cpus,
                "instance_caps": caps,
                "max_rooms": max_rooms,
                "gen_only": True,
                "base_seed": start_seed,
            },
            name=f"gen_n{n_scenes}_c{total_cpus}",
        )
        print(
            json.dumps(
                {
                    "scale_gen": True,
                    "seeds": seeds,
                    "instance_caps": caps,
                    "n_instances": len(caps),
                }
            ),
            flush=True,
        )
        # Chunk seeds across instances by capacity
        chunks: list[list[int]] = [[] for _ in caps]
        idx = 0
        for s in seeds:
            # pick instance with remaining capacity relative to chunk size target
            target = caps[idx % len(caps)]
            if len(chunks[idx % len(caps)]) >= max(1, (n_scenes + len(caps) - 1) // len(caps)):
                idx += 1
            chunks[idx % len(caps)].append(s)
            idx += 1
        results = []
        # Run workers with map; Modal respects max_containers on the function
        for chunk in chunks:
            if not chunk:
                continue
            part = list(
                indoor_gen_only_worker.map(chunk, [max_rooms] * len(chunk))
            )
            results.extend(part)
            for r in part:
                wb.log(
                    run,
                    {
                        "seed": r.get("seed"),
                        "ok": int(bool(r.get("ok"))),
                        "elapsed_sec": r.get("elapsed_sec"),
                        "approx_cost_usd": r.get("approx_cost_usd"),
                        "timed_out": int(bool(r.get("timed_out"))),
                        "phase": "gen",
                    },
                )
        wall = time.time() - t0
        oks = [r for r in results if r.get("ok")]
        summary = {
            "scale_gen": True,
            "n": len(results),
            "n_ok": len(oks),
            "n_fail": len(results) - len(oks),
            "wall_sec": wall,
            "scenes_per_hour": (len(oks) / wall * 3600.0) if wall > 0 else None,
            "instance_caps": caps,
            "results": results,
        }
        wb.log(run, {"n_ok": len(oks), "n_fail": summary["n_fail"], "wall_sec": wall})
        wb.finish(run)
        out = (
            PROJECT_DIR
            / "outputs"
            / "photoreal_flythrough_v4"
            / f"scale_gen_n{n_scenes}_c{total_cpus}_s{start_seed}_summary.json"
        )
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(summary, indent=2, default=str))
        print(json.dumps({"scale_gen_result": summary}, indent=2, default=str)[:20000])
        print(f"[scale-gen] wrote {out}", flush=True)
        if gen_only or total_gpus <= 0:
            return
        # Fall through to GPU render of successful blends when --gpus set
        ok_seeds = [int(r["seed"]) for r in oks if r.get("seed") is not None]
        if not ok_seeds:
            return
        print(
            json.dumps({"scale_render": True, "gpus": total_gpus, "seeds": ok_seeds}),
            flush=True,
        )
        # Sequential batches of size gpus
        render_results = []
        for i in range(0, len(ok_seeds), max(1, total_gpus)):
            batch = ok_seeds[i : i + max(1, total_gpus)]
            handles = [
                render_house_tour.spawn(
                    seed=s,
                    frames=frames,
                    res=res,
                    samples=samples,
                    video_fps=video_fps,
                    actor_seed=actor_seed,
                    with_terrain=False,
                    engine=engine,
                    scene_tag=tag,
                    planner=planner,
                    num_trajectories=num_trajectories,
                    planner_debug=planner_debug,
                    actor_locomotion=loco,
                    walk_speed_mps=walk_override,
                    max_actors=int(max_actors),
                )
                for s in batch
            ]
            for h in handles:
                render_results.append(h.get())
        print(json.dumps({"scale_render_n": len(render_results)}, indent=2, default=str)[:8000])
        return

    if batch_16:
        seeds = list(range(int(seed), int(seed) + 16))
        t0 = time.time()
        print(
            json.dumps(
                {
                    "batch": "indoor_gen_only_x16",
                    "seeds": seeds,
                    "max_rooms": max_rooms,
                    "cpu_per_worker": 4,
                    "mem_mb_per_worker": 15360,
                    "gpu": False,
                }
            ),
            flush=True,
        )
        results = list(
            indoor_gen_only_worker.map(seeds, [max_rooms] * len(seeds))
        )
        wall = time.time() - t0
        oks = [r for r in results if r.get("ok")]
        fails = [r for r in results if not r.get("ok")]
        elapsed_list = [float(r.get("elapsed_sec") or 0) for r in results]
        cost_sum = sum(float(r.get("approx_cost_usd") or 0) for r in results)
        summary = {
            "batch": "indoor_gen_only_x16",
            "n": len(results),
            "n_ok": len(oks),
            "n_fail": len(fails),
            "wall_sec": wall,
            "wall_min": round(wall / 60.0, 2),
            "per_scene_min_median": round(
                sorted(elapsed_list)[len(elapsed_list) // 2] / 60.0, 2
            )
            if elapsed_list
            else None,
            "per_scene_min_max": round(max(elapsed_list) / 60.0, 2) if elapsed_list else None,
            "approx_cost_usd_sum": round(cost_sum, 4),
            "seeds": seeds,
            "results": [
                {
                    "seed": r.get("seed"),
                    "ok": r.get("ok"),
                    "solve_max_rooms": r.get("solve_max_rooms"),
                    "elapsed_min": r.get("elapsed_min"),
                    "approx_cost_usd": r.get("approx_cost_usd"),
                    "blend": r.get("blend"),
                    "rc": r.get("rc"),
                }
                for r in results
            ],
        }
        print(json.dumps({"batch_result": summary}, indent=2, default=str)[:20000])
        out = (
            PROJECT_DIR
            / "outputs"
            / "photoreal_flythrough_v4"
            / f"batch16_s{seed}_summary.json"
        )
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(summary, indent=2, default=str))
        print(f"[batch16] wrote {out}", flush=True)
        return

    if bench_64cpu:
        meta = bench_indoor_gen_64.remote(seed=seed, max_rooms=max_rooms)
        print(json.dumps({"bench_result": meta}, indent=2, default=str)[:12000])
        out = PROJECT_DIR / "outputs" / "photoreal_flythrough_v4" / f"bench64_s{seed}_summary.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(meta, indent=2, default=str))
        print(f"[bench] wrote {out}", flush=True)
        return

    gen_meta = {"skipped": True}
    if not skip_generate:
        gen_meta = ensure_whole_house.remote(
            seed=seed,
            with_terrain=with_terrain,
            force=force_generate,
            max_rooms=None if with_terrain else max_rooms,
        )
        print(json.dumps({"generate": gen_meta}, indent=2, default=str)[:8000])
        if not gen_meta.get("ok"):
            print("FATAL: whole-house generation failed")
            return

    if gen_only:
        print(json.dumps({"gen_only": True, "generate": gen_meta}, indent=2, default=str)[:8000])
        return

    def _download_gallery(packed: dict) -> Path:
        remote_gallery = packed.get("gallery") or ""
        local_gallery = PROJECT_DIR / "outputs" / "photoreal_flythrough_v4" / packed["scene_id"]
        local_gallery.mkdir(parents=True, exist_ok=True)
        if not remote_gallery:
            return local_gallery
        remote_rel = remote_gallery
        if remote_rel.startswith(VOLUME_MOUNT + "/"):
            remote_rel = remote_rel[len(VOLUME_MOUNT) + 1 :]
        try:
            r = subprocess.run(
                [
                    "modal",
                    "volume",
                    "get",
                    "--force",
                    VOLUME_NAME,
                    remote_rel,
                    str(local_gallery.parent),
                ],
                check=False,
                capture_output=True,
                text=True,
                timeout=300,
            )
            if r.returncode != 0:
                print(
                    f"[warn] volume get rc={r.returncode} err={(r.stderr or '')[-500:]}",
                    flush=True,
                )
        except Exception as e:
            print(f"[warn] volume get failed: {e}", flush=True)
        return local_gallery

    def _finish(packed: dict) -> dict:
        print(
            json.dumps(
                {"render": packed.get("meta"), "gallery": packed.get("gallery")},
                indent=2,
                default=str,
            )[:8000]
        )
        local_gallery = _download_gallery(packed)
        summary = {
            "generate": gen_meta,
            "scene_id": packed.get("scene_id"),
            "remote_gallery": packed.get("gallery"),
            "local_gallery": str(local_gallery),
            "meta": packed.get("meta"),
        }
        (
            PROJECT_DIR
            / "outputs"
            / "photoreal_flythrough_v4"
            / f"{packed['scene_id']}_summary.json"
        ).write_text(json.dumps(summary, indent=2, default=str))
        print(json.dumps(summary, indent=2, default=str)[:12000])
        return summary

    if dual_render:
        # Sequential EEVEE → Cycles so free-space grid builds once (blend cache),
        # then Cycles reuses it. Parallel dual was ~2× planning wall on cache miss.
        eevee_samples = min(int(samples), 16)
        cycles_samples = min(max(int(samples), 16), 24)
        print(
            json.dumps(
                {
                    "dual_render": "sequential",
                    "eevee_samples": eevee_samples,
                    "cycles_samples": cycles_samples,
                    "note": "EEVEE first warms planner cache for Cycles",
                }
            ),
            flush=True,
        )
        eevee_packed = render_house_tour.remote(
            seed=seed,
            frames=frames,
            res=res,
            samples=eevee_samples,
            video_fps=video_fps,
            actor_seed=actor_seed,
            with_terrain=with_terrain,
            engine="EEVEE",
            scene_tag=tag,
            planner=planner,
            num_trajectories=num_trajectories,
            planner_debug=planner_debug,
            actor_locomotion=loco,
            walk_speed_mps=walk_override,
            max_actors=int(max_actors),
        )
        eevee_summary = _finish(eevee_packed)
        cycles_packed = render_house_tour.remote(
            seed=seed,
            frames=frames,
            res=res,
            samples=cycles_samples,
            video_fps=video_fps,
            actor_seed=actor_seed,
            with_terrain=with_terrain,
            engine="CYCLES",
            scene_tag=tag,
            planner=planner,
            num_trajectories=num_trajectories,
            planner_debug=planner_debug,
            actor_locomotion=loco,
            walk_speed_mps=walk_override,
            max_actors=int(max_actors),
        )
        cycles_summary = _finish(cycles_packed)
        out = {
            "eevee": eevee_summary,
            "cycles": cycles_summary,
        }
        dual_path = (
            PROJECT_DIR
            / "outputs"
            / "photoreal_flythrough_v4"
            / f"dual_s{seed}_f{frames}_summary.json"
        )
        dual_path.write_text(json.dumps(out, indent=2, default=str))
        print(f"[dual] wrote {dual_path}", flush=True)
        return

    packed = render_house_tour.remote(
        seed=seed,
        frames=frames,
        res=res,
        samples=samples,
        video_fps=video_fps,
        actor_seed=actor_seed,
        with_terrain=with_terrain,
        engine=engine,
        scene_tag=tag,
        planner=planner,
        num_trajectories=num_trajectories,
        planner_debug=planner_debug,
        actor_locomotion=loco,
        walk_speed_mps=walk_override,
        max_actors=int(max_actors),
    )
    _finish(packed)
