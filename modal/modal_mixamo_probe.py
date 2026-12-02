"""Cheap Mixamo import probe (no Cycles): scale strategies + walk AABB."""

from __future__ import annotations

from pathlib import Path

import modal

PROJECT = Path(__file__).resolve().parent.parent
VOLUME_NAME = "temp-data-volume"

app = modal.App("lbmca-mixamo-probe")
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=False)

url = "https://download.blender.org/release/Blender4.2/blender-4.2.8-linux-x64.tar.xz"
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install(
        "wget",
        "xz-utils",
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
        f"set -e; wget -q -O /tmp/b.tar.xz {url}; "
        "tar -xJf /tmp/b.tar.xz -C /opt; ln -sfn /opt/blender-4.2.8-linux-x64 /opt/blender; "
        "ln -sfn /opt/blender/blender /usr/local/bin/blender; rm -f /tmp/b.tar.xz"
    )
    .pip_install("numpy")
    .add_local_dir(str(PROJECT / "models" / "mixamo" / "realistic"), remote_path="/mixamo")
    .add_local_file(
        str(PROJECT / "modal" / "_mixamo_probe_blend.py"),
        remote_path="/_mixamo_probe_blend.py",
    )
)


@app.function(image=image, volumes={"/mnt": volume}, timeout=600, memory=8192, cpu=2)
def probe(character: str = "Remy") -> dict:
    import subprocess
    from pathlib import Path as P

    src = P("/_mixamo_probe_blend.py").read_text()
    src = src.replace("CHARACTER_PLACEHOLDER", character)
    P("/tmp/probe.py").write_text(src)
    p = subprocess.run(
        ["blender", "-b", "-P", "/tmp/probe.py"], capture_output=True, text=True
    )
    out = (p.stdout or "") + (p.stderr or "")
    keys = (
        "BONES",
        "mesh_parents",
        "mods",
        "REST_",
        "A_ARM",
        "B_ROOT",
        "C_BOTH",
        "WALK_",
        "DONE",
        "Error",
        "Traceback",
        "Syntax",
    )
    lines = [ln for ln in out.splitlines() if any(k in ln for k in keys)]
    for ln in lines:
        print(ln, flush=True)
    if p.returncode != 0:
        print(out[-4000:], flush=True)
        raise RuntimeError(f"probe failed rc={p.returncode}")
    return {"lines": lines}


@app.local_entrypoint()
def main(character: str = "Remy"):
    print(probe.remote(character=character))
