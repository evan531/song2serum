"""CLI utility to inspect Serum 2's exposed VST3 parameter names and indices.

Usage:
    python -m src.synth.inspect_vst
    python -m src.synth.inspect_vst --output serum2_params.json
    python -m src.synth.inspect_vst --match-config configs/bass_v1.json --write-indices
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.config import DEFAULT_CONFIG_PATH, EnvSettings, SynthConfig
from src.synth.host import SerumHost


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Dump Serum 2's exposed VST3 parameter names and indices."
    )
    parser.add_argument(
        "--vst-path",
        type=Path,
        default=None,
        help="Path to Serum2.vst3 (defaults to SERUM_VST_PATH from .env).",
    )
    parser.add_argument(
        "--plugin-name",
        type=str,
        default=None,
        help="Plugin name inside multi-plugin VST3 bundle (defaults to SERUM_PLUGIN_NAME / 'Serum 2').",
    )
    parser.add_argument(
        "--backend",
        choices=["pedalboard", "dawdreamer"],
        default="pedalboard",
        help="VST3 host backend to use.",
    )
    parser.add_argument(
        "--filter",
        type=str,
        default="",
        help="Optional case-insensitive substring filter for parameter names.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional JSON file path to dump all exposed parameters.",
    )
    parser.add_argument(
        "--match-config",
        type=Path,
        default=None,
        help="Verify parameter names in a schema JSON (e.g. configs/bass_v1.json).",
    )
    parser.add_argument(
        "--write-indices",
        action="store_true",
        help="When used with --match-config, write resolved vst_index & vst_param_name back to the config.",
    )
    args = parser.parse_args(argv)

    env = EnvSettings.from_env()
    vst_path = args.vst_path or env.serum_vst_path
    plugin_name = args.plugin_name or env.serum_plugin_name

    print(f"Loading VST3 ({args.backend}, plugin='{plugin_name}'): {vst_path}")
    host = SerumHost(vst_path=vst_path, backend=args.backend, plugin_name=plugin_name)
    params = host.list_parameters()
    print(f"Found {len(params)} exposed VST3 parameters.\n")

    filt = args.filter.lower().strip()
    filtered = [p for p in params if not filt or filt in p.name.lower()]
    for p in filtered:
        print(f"[{p.index:4d}] {p.name:<45s}  raw={p.raw_value:.4f}")

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        dump = [
            {"index": p.index, "name": p.name, "raw_value": round(p.raw_value, 6)}
            for p in params
        ]
        args.output.write_text(json.dumps(dump, indent=2), encoding="utf-8")
        print(f"\nWrote {len(dump)} parameters to {args.output}")

    if args.match_config:
        cfg_path = args.match_config or DEFAULT_CONFIG_PATH
        cfg = SynthConfig.from_json(cfg_path)
        raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        matched = 0
        missing: list[str] = []

        print(f"\nChecking schema '{cfg_path}' against Serum 2 VST3:")
        for entry, spec in zip(raw_cfg["parameters"], cfg.parameters):
            try:
                info = host.resolve_param(spec)
                matched += 1
                print(f"  OK   {spec.name:<24s} -> [{info.index:4d}] {info.name}")
                if args.write_indices:
                    entry["vst_index"] = info.index
                    entry["vst_param_name"] = info.name
            except (KeyError, IndexError):
                missing.append(f"{spec.name} ('{spec.vst_param_name}')")
                print(f"  MISS {spec.name:<24s} -> '{spec.vst_param_name}' not found")

        print(f"\nMatched {matched}/{len(cfg.parameters)} parameters.")
        if missing:
            print("Missing:", ", ".join(missing))
        if args.write_indices:
            cfg_path.write_text(json.dumps(raw_cfg, indent=2) + "\n", encoding="utf-8")
            print(f"Updated resolved indices in {cfg_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
