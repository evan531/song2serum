"""Stage 4: Sharded FLAC + Parameter Dataset Generator.

Uses existing `.SerumPreset` / `.fxp` files as seeds, mutates parameters defined
in `configs/bass_v1.json` (plus controlled randomization), renders 2.0s C2
one-shots through Serum 2, optionally applies domain randomization, and packs
lossless FLAC audio + JSON labels into WebDataset-compatible `.tar` shards in
`DATASET_OUTPUT_DIR` (`data/shards/`).

Never writes thousands of loose WAV files to disk.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import io
import json
import multiprocessing
import tarfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
from tqdm import tqdm

from src.config import DEFAULT_CONFIG_PATH, EnvSettings, ParamSpec, SynthConfig
from src.synth.host import (
    SerumHost,
    SynthBackend,
    apply_domain_randomization,
    discover_presets,
)


def encode_flac_bytes(audio: np.ndarray, sample_rate: int, subtype: str = "PCM_16") -> bytes:
    """Encode a 1D float32 waveform to lossless FLAC bytes in memory."""
    import soundfile as sf

    buf = io.BytesIO()
    sf.write(buf, np.asarray(audio, dtype=np.float32), sample_rate, format="FLAC", subtype=subtype)
    return buf.getvalue()


def decode_flac_bytes(data: bytes) -> tuple[np.ndarray, int]:
    """Decode lossless FLAC bytes from memory into a float32 numpy array."""
    import soundfile as sf

    buf = io.BytesIO(data)
    audio, sr = sf.read(buf, dtype="float32", always_2d=False)
    return np.asarray(audio, dtype=np.float32), int(sr)


def mutate_parameters(
    base_params: dict[str, float],
    config: SynthConfig,
    rng: np.random.Generator,
    full_random_prob: float = 0.15,
) -> tuple[dict[str, float], list[float], dict[str, int]]:
    """Mutate a seed preset's schema parameters within active ranges.

    Returns:
        - `vst_values`: dict mapping `param.name` -> normalized `[0.0, 1.0]` VST value
        - `continuous_targets`: ordered list of continuous targets matching `config.continuous_params`
        - `categorical_targets`: dict mapping categorical `param.name` -> integer class index
    """
    full_random = bool(rng.random() < full_random_prob)
    vst_values: dict[str, float] = {}
    continuous_targets: list[float] = []
    categorical_targets: dict[str, int] = {}

    for spec in config.parameters:
        lo, hi = spec.value_range
        base_val = float(base_params.get(spec.name, 0.5 * (lo + hi)))
        base_val = float(np.clip(base_val, lo, hi))

        if spec.type == "continuous":
            if full_random:
                val = float(rng.uniform(lo, hi))
            else:
                val = float(np.clip(base_val + rng.normal(0.0, spec.mutation_sigma), lo, hi))
            vst_values[spec.name] = val
            continuous_targets.append(val)
        else:
            assert spec.num_classes is not None
            if full_random or rng.random() < spec.mutation_prob:
                cls_idx = int(rng.integers(0, spec.num_classes))
            else:
                cls_idx = spec.normalized_to_class(base_val)
            val = spec.class_to_normalized(cls_idx)
            vst_values[spec.name] = val
            categorical_targets[spec.name] = cls_idx

    return vst_values, continuous_targets, categorical_targets


class TarShardWriter:
    """Writes WebDataset-compatible `.tar` shards containing lossless FLAC + JSON pairs."""

    def __init__(
        self,
        output_dir: Path | str,
        samples_per_shard: int = 2500,
        prefix: str = "shard",
    ) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.samples_per_shard = max(1, int(samples_per_shard))
        self.prefix = prefix

        self._shard_idx = 0
        self._in_shard_count = 0
        self._total_written = 0
        self._tar: tarfile.TarFile | None = None
        self.shard_paths: list[Path] = []

    def _open_next_shard(self) -> None:
        self._close_current_shard()
        shard_path = self.output_dir / f"{self.prefix}_{self._shard_idx:05d}.tar"
        self._tar = tarfile.open(shard_path, mode="w")
        self.shard_paths.append(shard_path)
        self._shard_idx += 1
        self._in_shard_count = 0

    def _close_current_shard(self) -> None:
        if self._tar is not None:
            self._tar.close()
            self._tar = None

    def write_sample(
        self,
        sample_id: str,
        audio: np.ndarray,
        sample_rate: int,
        metadata: dict[str, Any],
    ) -> None:
        if self._tar is None or self._in_shard_count >= self.samples_per_shard:
            self._open_next_shard()
        assert self._tar is not None

        flac_bytes = encode_flac_bytes(audio, sample_rate)
        flac_info = tarfile.TarInfo(name=f"{sample_id}.flac")
        flac_info.size = len(flac_bytes)
        self._tar.addfile(flac_info, io.BytesIO(flac_bytes))

        json_bytes = json.dumps(metadata, separators=(",", ":")).encode("utf-8")
        json_info = tarfile.TarInfo(name=f"{sample_id}.json")
        json_info.size = len(json_bytes)
        self._tar.addfile(json_info, io.BytesIO(json_bytes))

        self._in_shard_count += 1
        self._total_written += 1

    def close(self) -> None:
        self._close_current_shard()

    def __enter__(self) -> "TarShardWriter":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    @property
    def total_written(self) -> int:
        return self._total_written


@dataclass
class DatasetGenStats:
    total_samples: int
    skipped_silent: int
    num_shards: int
    shard_paths: list[Path]
    manifest_path: Path
    elapsed_sec: float = 0.0


def _run_generation_loop(
    host: SerumHost,
    config: SynthConfig,
    out_dir: Path,
    seed_presets: list[Path],
    num_samples: int,
    samples_per_shard: int,
    mutations_per_preset: int,
    domain_rand_prob: float,
    full_random_prob: float,
    min_rms: float,
    seed: int,
    shard_prefix: str = "shard",
    sample_id_prefix: str | None = None,
    show_progress: bool = True,
    progress_interval: int = 0,
    progress_callback: Callable[[int, int, int], None] | None = None,
) -> tuple[int, int, list[Path]]:
    """Core generation loop shared by single-process and multi-process workers."""
    rng = np.random.default_rng(seed)
    muts_per_preset = max(1, int(mutations_per_preset))
    id_prefix = sample_id_prefix or config.instrument

    skipped_silent = 0
    written = 0
    max_attempts = max(num_samples * 3, num_samples + 100)
    attempts = 0

    current_preset_name = "init"
    base_params: dict[str, float] | None = None
    remaining_for_preset = 0
    active_presets = list(seed_presets)

    with TarShardWriter(
        out_dir, samples_per_shard=samples_per_shard, prefix=shard_prefix
    ) as writer:
        pbar = (
            tqdm(total=num_samples, desc=f"Generating {shard_prefix}", unit="sample")
            if show_progress
            else None
        )
        while written < num_samples and attempts < max_attempts:
            attempts += 1

            # Load a new seed preset only once every `mutations_per_preset` samples
            if base_params is None or remaining_for_preset <= 0:
                loaded_name = "init"
                while active_presets:
                    pick_idx = int(rng.integers(0, len(active_presets)))
                    preset_path = active_presets[pick_idx]
                    if host.load_preset(preset_path):
                        loaded_name = preset_path.name
                        break
                    # Remove unsupported presets (e.g. legacy .fxp on Serum 2 VST3) so we don't retry them
                    active_presets.pop(pick_idx)
                current_preset_name = loaded_name
                base_params = host.get_schema_params(config)
                remaining_for_preset = muts_per_preset

            vst_vals, cont_targets, cat_targets = mutate_parameters(
                base_params,
                config=config,
                rng=rng,
                full_random_prob=full_random_prob,
            )
            host.set_schema_params(config, vst_vals)

            audio = host.render_note(contract=config.audio_contract, normalize=False)
            if not np.all(np.isfinite(audio)):
                skipped_silent += 1
                remaining_for_preset -= 1
                continue

            rms = float(np.sqrt(np.mean(audio * audio)))
            if rms < min_rms:
                skipped_silent += 1
                # If a preset repeatedly renders silent, force a fresh preset next attempt
                remaining_for_preset -= 1
                continue

            # Peak-normalize after checking RMS so truly silent patches aren't amplified noise
            peak = float(np.max(np.abs(audio)))
            audio = (audio * (0.99 / max(peak, 1e-7))).astype(np.float32)

            dr_meta: dict[str, Any] = {"applied": False}
            if rng.random() < domain_rand_prob:
                audio, dr_meta = apply_domain_randomization(
                    audio, config.audio_contract.sample_rate, rng
                )

            sample_id = f"{id_prefix}_{written:06d}"
            sample_meta = {
                "sample_id": sample_id,
                "instrument": config.instrument,
                "seed_preset": current_preset_name,
                "continuous": [round(float(x), 6) for x in cont_targets],
                "categorical": {k: int(v) for k, v in cat_targets.items()},
                "params": {k: round(float(v), 6) for k, v in vst_vals.items()},
                "domain_randomization": dr_meta,
            }
            writer.write_sample(
                sample_id=sample_id,
                audio=audio,
                sample_rate=config.audio_contract.sample_rate,
                metadata=sample_meta,
            )
            written += 1
            remaining_for_preset -= 1
            if pbar is not None:
                pbar.update(1)
            if (
                progress_callback is not None
                and progress_interval > 0
                and written % progress_interval == 0
            ):
                progress_callback(written, num_samples, skipped_silent)

        if pbar is not None:
            pbar.close()
        shard_paths = list(writer.shard_paths)

    return written, skipped_silent, shard_paths


def _worker_entry(worker_kwargs: dict[str, Any]) -> dict[str, Any]:
    """Top-level spawn-safe worker entry point for parallel VST3 rendering."""
    worker_id = int(worker_kwargs["worker_id"])
    # Stagger parallel Serum 2 startups so Windows/VS Code don't lock up
    time.sleep(worker_id * 0.4)

    config = SynthConfig.from_json(Path(worker_kwargs["config_path"]))
    host = SerumHost(
        vst_path=Path(worker_kwargs["vst_path"]),
        sample_rate=config.audio_contract.sample_rate,
        backend=worker_kwargs["backend"],
        plugin_name=worker_kwargs["plugin_name"],
    )
    seed_presets = [Path(p) for p in worker_kwargs["seed_presets"]]
    target_samples = int(worker_kwargs["num_samples"])

    t0 = time.perf_counter()

    def _log_progress(written_count: int, total_count: int, skipped_count: int) -> None:
        dt = time.perf_counter() - t0
        rate = written_count / max(dt, 1e-6)
        eta_min = ((total_count - written_count) / max(rate, 1e-6)) / 60.0
        print(
            f"  [Worker {worker_id:02d}] {written_count}/{total_count} samples "
            f"({rate:.1f} samples/s, skipped={skipped_count}, eta={eta_min:.1f}m)",
            flush=True,
        )

    written, skipped, shard_paths = _run_generation_loop(
        host=host,
        config=config,
        out_dir=Path(worker_kwargs["output_dir"]),
        seed_presets=seed_presets,
        num_samples=target_samples,
        samples_per_shard=int(worker_kwargs["samples_per_shard"]),
        mutations_per_preset=int(worker_kwargs["mutations_per_preset"]),
        domain_rand_prob=float(worker_kwargs["domain_rand_prob"]),
        full_random_prob=float(worker_kwargs["full_random_prob"]),
        min_rms=float(worker_kwargs["min_rms"]),
        seed=int(worker_kwargs["seed"]),
        shard_prefix=f"shard_w{worker_id:02d}",
        sample_id_prefix=f"{config.instrument}_w{worker_id:02d}",
        show_progress=False,
        progress_interval=250,
        progress_callback=_log_progress,
    )
    elapsed = time.perf_counter() - t0
    return {
        "worker_id": worker_id,
        "written": written,
        "skipped_silent": skipped,
        "shard_paths": [str(p) for p in shard_paths],
        "elapsed_sec": elapsed,
    }


def _resolve_seed_presets(
    presets_dir: Path | str | None,
    config: SynthConfig,
    use_keyword_filter: bool,
    backend: SynthBackend = "pedalboard",
) -> list[Path]:
    if presets_dir is None:
        return []
    keywords = config.preset_filter_keywords if use_keyword_filter else None
    exclude_keywords = config.preset_exclude_keywords if use_keyword_filter else None
    seed_presets = discover_presets(
        presets_dir, keywords=keywords, exclude_keywords=exclude_keywords
    )
    if not seed_presets and use_keyword_filter:
        seed_presets = discover_presets(
            presets_dir, keywords=None, exclude_keywords=exclude_keywords
        )

    if backend == "pedalboard" and seed_presets:
        native_exts = {".serumpreset", ".vstpreset"}
        native_presets = [p for p in seed_presets if p.suffix.lower() in native_exts]
        if native_presets:
            fxp_skipped = sum(1 for p in seed_presets if p.suffix.lower() == ".fxp")
            seed_presets = native_presets
            print(
                f"Seed presets ({backend}): using {len(seed_presets)} real "
                f".SerumPreset/.vstpreset files (skipped {fxp_skipped} legacy .fxp files)."
            )
        elif use_keyword_filter:
            # Keyword filter may have matched only legacy .fxp files while native presets exist elsewhere
            all_presets = discover_presets(presets_dir, keywords=None)
            all_native = [p for p in all_presets if p.suffix.lower() in native_exts]
            if all_native:
                fxp_skipped = sum(1 for p in all_presets if p.suffix.lower() == ".fxp")
                seed_presets = all_native
                print(
                    f"Seed presets ({backend}): keyword filter matched no native presets; "
                    f"using {len(seed_presets)} real .SerumPreset/.vstpreset files "
                    f"(skipped {fxp_skipped} legacy .fxp files)."
                )
    return seed_presets


def _write_manifest(
    out_dir: Path,
    config: SynthConfig,
    written: int,
    skipped_silent: int,
    samples_per_shard: int,
    mutations_per_preset: int,
    num_seed_presets: int,
    shard_paths: list[Path],
) -> Path:
    manifest_path = out_dir / "manifest.json"
    manifest = {
        "schema_version": config.schema_version,
        "instrument": config.instrument,
        "total_samples": written,
        "skipped_silent": skipped_silent,
        "samples_per_shard": samples_per_shard,
        "mutations_per_preset": mutations_per_preset,
        "num_seed_presets": num_seed_presets,
        "shards": [p.name for p in shard_paths],
        "config": config.to_dict(),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest_path


def generate_sharded_dataset(
    host: SerumHost,
    config: SynthConfig,
    output_dir: Path | str,
    presets_dir: Path | str | None = None,
    num_samples: int = 25000,
    samples_per_shard: int = 2500,
    mutations_per_preset: int = 20,
    domain_rand_prob: float = 0.35,
    full_random_prob: float = 0.15,
    use_keyword_filter: bool = True,
    min_rms: float = 1e-4,
    seed: int = 42,
) -> DatasetGenStats:
    """Generate a sharded FLAC + parameter dataset using a single Serum 2 host."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    backend: SynthBackend = getattr(host, "backend", "pedalboard")
    seed_presets = _resolve_seed_presets(
        presets_dir, config, use_keyword_filter, backend=backend
    )

    t0 = time.perf_counter()
    written, skipped_silent, shard_paths = _run_generation_loop(
        host=host,
        config=config,
        out_dir=out_dir,
        seed_presets=seed_presets,
        num_samples=num_samples,
        samples_per_shard=samples_per_shard,
        mutations_per_preset=mutations_per_preset,
        domain_rand_prob=domain_rand_prob,
        full_random_prob=full_random_prob,
        min_rms=min_rms,
        seed=seed,
        show_progress=True,
    )
    elapsed = time.perf_counter() - t0

    manifest_path = _write_manifest(
        out_dir=out_dir,
        config=config,
        written=written,
        skipped_silent=skipped_silent,
        samples_per_shard=samples_per_shard,
        mutations_per_preset=mutations_per_preset,
        num_seed_presets=len(seed_presets),
        shard_paths=shard_paths,
    )

    return DatasetGenStats(
        total_samples=written,
        skipped_silent=skipped_silent,
        num_shards=len(shard_paths),
        shard_paths=shard_paths,
        manifest_path=manifest_path,
        elapsed_sec=elapsed,
    )


def generate_sharded_dataset_parallel(
    config_path: Path | str,
    vst_path: Path | str,
    plugin_name: str | None,
    backend: SynthBackend,
    output_dir: Path | str,
    presets_dir: Path | str | None = None,
    num_samples: int = 25000,
    samples_per_shard: int = 2500,
    mutations_per_preset: int = 20,
    workers: int = 4,
    domain_rand_prob: float = 0.35,
    full_random_prob: float = 0.15,
    use_keyword_filter: bool = True,
    min_rms: float = 1e-4,
    seed: int = 42,
) -> DatasetGenStats:
    """Generate sharded FLAC datasets across multiple parallel Serum 2 worker processes."""
    cfg_path = Path(config_path)
    config = SynthConfig.from_json(cfg_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seed_presets = _resolve_seed_presets(
        presets_dir, config, use_keyword_filter, backend=backend
    )

    num_workers = max(1, min(int(workers), num_samples))
    base_count = num_samples // num_workers
    remainder = num_samples % num_workers
    worker_counts = [base_count + (1 if i < remainder else 0) for i in range(num_workers)]

    t0 = time.perf_counter()
    ctx = multiprocessing.get_context("spawn")
    all_shards: list[Path] = []
    total_written = 0
    total_skipped = 0

    print(
        f"Spawning {num_workers} parallel Serum 2 workers "
        f"(mutations_per_preset={mutations_per_preset}, total_target={num_samples})..."
    )
    with ProcessPoolExecutor(max_workers=num_workers, mp_context=ctx) as pool:
        futures = []
        for w_idx, count in enumerate(worker_counts):
            payload = {
                "worker_id": w_idx,
                "config_path": str(cfg_path),
                "vst_path": str(vst_path),
                "plugin_name": plugin_name,
                "backend": backend,
                "output_dir": str(out_dir),
                "seed_presets": [str(p) for p in seed_presets],
                "num_samples": count,
                "samples_per_shard": samples_per_shard,
                "mutations_per_preset": mutations_per_preset,
                "domain_rand_prob": domain_rand_prob,
                "full_random_prob": full_random_prob,
                "min_rms": min_rms,
                "seed": seed + w_idx * 100003,
            }
            futures.append(pool.submit(_worker_entry, payload))

        for fut in as_completed(futures):
            res = fut.result()
            total_written += int(res["written"])
            total_skipped += int(res["skipped_silent"])
            all_shards.extend(Path(p) for p in res["shard_paths"])
            w_rate = res["written"] / max(res["elapsed_sec"], 1e-6)
            print(
                f"  Worker {res['worker_id']:02d} finished: "
                f"{res['written']} samples in {res['elapsed_sec']:.1f}s ({w_rate:.1f} samples/s)"
            )

    all_shards.sort(key=lambda p: p.name)
    elapsed = time.perf_counter() - t0

    manifest_path = _write_manifest(
        out_dir=out_dir,
        config=config,
        written=total_written,
        skipped_silent=total_skipped,
        samples_per_shard=samples_per_shard,
        mutations_per_preset=mutations_per_preset,
        num_seed_presets=len(seed_presets),
        shard_paths=all_shards,
    )

    return DatasetGenStats(
        total_samples=total_written,
        skipped_silent=total_skipped,
        num_shards=len(all_shards),
        shard_paths=all_shards,
        manifest_path=manifest_path,
        elapsed_sec=elapsed,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate sharded FLAC + parameter datasets from Serum 2."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--vst-path", type=Path, default=None)
    parser.add_argument("--plugin-name", type=str, default=None)
    parser.add_argument("--presets-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--backend", choices=["pedalboard", "dawdreamer"], default="pedalboard"
    )
    parser.add_argument("--num-samples", type=int, default=25000)
    parser.add_argument("--samples-per-shard", type=int, default=2500)
    parser.add_argument(
        "--mutations-per-preset",
        type=int,
        default=20,
        help="Number of mutated renders per loaded seed preset (reduces slow VST preset reloads).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of parallel Serum 2 worker processes (e.g. 4-8 on multi-core CPUs).",
    )
    parser.add_argument("--domain-rand-prob", type=float, default=0.35)
    parser.add_argument("--full-random-prob", type=float, default=0.15)
    parser.add_argument("--no-keyword-filter", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    env = EnvSettings.from_env()
    config = SynthConfig.from_json(args.config)
    vst_path = args.vst_path or env.serum_vst_path
    plugin_name = args.plugin_name or env.serum_plugin_name
    presets_dir = args.presets_dir or env.presets_dir
    output_dir = args.output_dir or env.dataset_output_dir

    if args.workers > 1:
        stats = generate_sharded_dataset_parallel(
            config_path=args.config,
            vst_path=vst_path,
            plugin_name=plugin_name,
            backend=args.backend,
            output_dir=output_dir,
            presets_dir=presets_dir,
            num_samples=args.num_samples,
            samples_per_shard=args.samples_per_shard,
            mutations_per_preset=args.mutations_per_preset,
            workers=args.workers,
            domain_rand_prob=args.domain_rand_prob,
            full_random_prob=args.full_random_prob,
            use_keyword_filter=not args.no_keyword_filter,
            seed=args.seed,
        )
    else:
        host = SerumHost(
            vst_path=vst_path,
            sample_rate=config.audio_contract.sample_rate,
            backend=args.backend,
            plugin_name=plugin_name,
        )
        stats = generate_sharded_dataset(
            host=host,
            config=config,
            output_dir=output_dir,
            presets_dir=presets_dir,
            num_samples=args.num_samples,
            samples_per_shard=args.samples_per_shard,
            mutations_per_preset=args.mutations_per_preset,
            domain_rand_prob=args.domain_rand_prob,
            full_random_prob=args.full_random_prob,
            use_keyword_filter=not args.no_keyword_filter,
            seed=args.seed,
        )

    rate = stats.total_samples / max(stats.elapsed_sec, 1e-6)
    est_25k_min = (25000.0 / max(rate, 1e-6)) / 60.0
    print(
        f"Done! Wrote {stats.total_samples} samples across {stats.num_shards} shards "
        f"in {stats.elapsed_sec:.1f}s ({rate:.1f} samples/s, est. {est_25k_min:.1f} min for 25k). "
        f"Skipped {stats.skipped_silent} silent. Manifest: {stats.manifest_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
