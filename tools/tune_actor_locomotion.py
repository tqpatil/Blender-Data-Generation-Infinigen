#!/usr/bin/env python3
"""List / preview Mixamo actor walk presets (no Blender required).

Examples:
  python tools/tune_actor_locomotion.py
  python tools/tune_actor_locomotion.py --preset casual --distance 2.0
  python tools/tune_actor_locomotion.py --preset brisk --walk-speed-mps 1.15
  python tools/tune_actor_locomotion.py --compare

Then render with:
  modal run modal/modal_synth_inf1_house.py ... --actor-locomotion casual
  modal run modal/modal_synth_inf1_house.py ... --actor-locomotion brisk --walk-speed-mps 1.15
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lbmca.synth.actor_locomotion import (  # noqa: E402
    list_presets,
    preview_walk,
    resolve_locomotion,
)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--preset", default=None, help="Preset name (default from JSON)")
    ap.add_argument("--walk-speed-mps", type=float, default=None, help="Override m/s")
    ap.add_argument("--distance", type=float, default=2.0, help="Sample walk distance (m)")
    ap.add_argument("--fps", type=float, default=15.0)
    ap.add_argument("--compare", action="store_true", help="Show all presets side by side")
    ap.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional path to actor_locomotion.json",
    )
    args = ap.parse_args()

    presets = list_presets(args.config)
    if not presets:
        raise SystemExit("No presets found in configs/actor_locomotion.json")

    print("Actor locomotion presets (edit configs/actor_locomotion.json):\n")
    if args.compare or args.preset is None and args.walk_speed_mps is None:
        print(f"{'preset':<10} {'m/s':>6} {'emote_f':>10} {'walk_f':>10}  {'2m walk':>10}  label")
        for name, p in presets.items():
            prev = preview_walk(p, distance_m=float(args.distance), fps=float(args.fps))
            print(
                f"{name:<10} {p.walk_speed_mps:>6.2f} "
                f"{p.emote_frames[0]}-{p.emote_frames[1]:>2} "
                f"{p.walk_frames[0]:>4}-{p.walk_frames[1]:<3} "
                f"{prev['duration_s']:>8.2f}s   {p.label}"
            )
        print(
            "\nTip: Mixamo Walking gait is ~1.0–1.2 m/s. "
            "legacy 0.55 often looks like skating.\n"
            "Pick one, edit the JSON, or override:\n"
            "  --actor-locomotion casual\n"
            "  --actor-locomotion casual --walk-speed-mps 1.15\n"
        )
        if args.preset is None and args.walk_speed_mps is None:
            return

    params = resolve_locomotion(
        args.preset,
        walk_speed_mps=args.walk_speed_mps,
        config_path=args.config,
    )
    prev = preview_walk(params, distance_m=float(args.distance), fps=float(args.fps))
    print("Resolved:")
    print(json.dumps({"params": params.as_dict(), "preview": prev}, indent=2))


if __name__ == "__main__":
    main()
