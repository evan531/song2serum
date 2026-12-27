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
from typing import Any, Callable, Sequence

import numpy as np
from tqdm import tqdm

from src.config import DEFAULT_CONFIG_PATH, EnvSettings, ParamSpec, SynthConfig
from src.synth.host import (
    SerumHost,
    SynthBackend,
    apply_domain_randomization,
    discover_presets,
    load_preset_manifest,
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


def _canonical_path_key(path: Path | str) -> str:
    """Return a normalized lowercase path key for deduplication and grouping."""
    p = Path(path)
    try:
        return str(p.resolve()).lower()
    except OSError:
        return str(p).lower()


def _clean_parameters_from_base(
    base_params: dict[str, float],
    config: SynthConfig,
) -> tuple[dict[str, float], list[float], dict[str, int]]:
    """Build unmutated VST values and quantized targets directly from a preset's base params."""
    vst_values: dict[str, float] = {}
    continuous_targets: list[float] = []
    categorical_targets: dict[str, int] = {}

    for spec in config.parameters:
        lo, hi = spec.value_range
        base_val = float(base_params.get(spec.name, 0.5 * (lo + hi)))
        base_val = float(np.clip(base_val, lo, hi))

        if spec.type == "continuous":
            vst_values[spec.name] = base_val
            continuous_targets.append(base_val)
        else:
            assert spec.num_classes is not None
            cls_idx = spec.normalized_to_class(base_val)
            val = spec.class_to_normalized(cls_idx)
            vst_values[spec.name] = val
            categorical_targets[spec.name] = cls_idx

    return vst_values, continuous_targets, categorical_targets


def _load_preset_parent_groups(
    presets: list[Path],
    preset_manifest: Path | str | None,
) -> dict[str, list[Path]]:
    """Group seed presets by their canonical `base_parent` from `preset_manifest` (if present).

    Hybrids sharing the same `base_parent` are placed in the same group as that parent so
    preset-disjoint train/val splits never leak a real preset across splits.
    """
    hybrid_to_parent: dict[str, str] = {}
    if preset_manifest is not None:
        manifest_path = Path(preset_manifest)
        if manifest_path.is_file():
            try:
                raw = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                raw = None
            if isinstance(raw, dict) and isinstance(raw.get("hybrid_metadata"), dict):
                for hybrid_str, meta in raw["hybrid_metadata"].items():
                    if not isinstance(meta, dict):
                        continue
                    base_parent = meta.get("base_parent")
                    if not base_parent:
                        continue
                    h_path = Path(str(hybrid_str))
                    if not h_path.is_absolute():
                        cand = manifest_path.parent / h_path
                        h_path = cand if cand.exists() else h_path
                    p_path = Path(str(base_parent))
                    if not p_path.is_absolute():
                        cand = manifest_path.parent / p_path
                        p_path = cand if cand.exists() else p_path
                    hybrid_to_parent[_canonical_path_key(h_path)] = _canonical_path_key(p_path)

    groups: dict[str, list[Path]] = {}
    for preset in presets:
        key = _canonical_path_key(preset)
        root_key = key
        visited: set[str] = {root_key}
        while root_key in hybrid_to_parent:
            nxt = hybrid_to_parent[root_key]
            if nxt in visited:
                break
            visited.add(nxt)
            root_key = nxt
        groups.setdefault(root_key, []).append(preset)
    return groups


def split_presets_by_group(
    presets: Sequence[Path],
    parent_groups: dict[str, list[Path]],
    val_fraction: float,
    seed: int = 42,
) -> tuple[list[Path], list[Path]]:
    """Deterministically split presets into disjoint train/val sets along whole parent groups.

    Ensures both splits are non-empty whenever `val_fraction > 0` and there are at least 2 groups.
    """
    if not (0.0 <= val_fraction < 1.0):
        raise ValueError(f"val_fraction must be in [0.0, 1.0), got {val_fraction}")

    preset_list = list(presets)
    if val_fraction == 0.0 or len(preset_list) < 2:
        return preset_list, []

    preset_keys = {_canonical_path_key(p) for p in preset_list}
    grouped: dict[str, list[Path]] = {}
    assigned: set[str] = set()
    for gkey in sorted(parent_groups.keys()):
        members = [p for p in parent_groups[gkey] if _canonical_path_key(p) in preset_keys]
        if members:
            grouped[gkey] = members
            for m in members:
                assigned.add(_canonical_path_key(m))
    for p in preset_list:
        pk = _canonical_path_key(p)
        if pk not in assigned:
            grouped.setdefault(pk, []).append(p)
            assigned.add(pk)

    group_keys = sorted(grouped.keys())
    if len(group_keys) < 2:
        return preset_list, []

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(group_keys))
    shuffled_keys = [group_keys[int(i)] for i in perm]

    total_presets = sum(len(grouped[k]) for k in group_keys)
    target_val = max(1, int(round(total_presets * val_fraction)))

    val_key_set: set[str] = set()
    val_count = 0
    remaining_for_train = len(shuffled_keys)
    for gkey in shuffled_keys:
        if remaining_for_train <= 1:
            break
        g_size = len(grouped[gkey])
        if val_count == 0:
            val_key_set.add(gkey)
            val_count += g_size
            remaining_for_train -= 1
            if val_count >= target_val:
                break
        else:
            new_count = val_count + g_size
            if new_count <= target_val or abs(new_count - target_val) < abs(val_count - target_val):
                val_key_set.add(gkey)
                val_count = new_count
                remaining_for_train -= 1
                if val_count >= target_val:
                    break

    train_presets = [p for k in group_keys if k not in val_key_set for p in grouped[k]]
    val_presets = [p for k in group_keys if k in val_key_set for p in grouped[k]]
    return train_presets, val_presets


def _partition_presets_for_workers(
    presets: list[Path],
    num_workers: int,
    seed: int,
) -> list[list[Path]]:
    """Partition presets across parallel workers when enough presets exist for full coverage."""
    if num_workers <= 1 or len(presets) < 2 * num_workers:
        return [list(presets) for _ in range(max(1, num_workers))]
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(presets))
    shuffled = [presets[int(i)] for i in order]
    return [shuffled[i::num_workers] for i in range(num_workers)]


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
    include_clean_seeds: bool = False,
    pitch_aug_prob: float = 0.0,
    midi_min: int = 28,
    midi_max: int = 43,
) -> tuple[int, int, list[Path]]:
    """Core generation loop shared by single-process and multi-process workers."""
    rng = np.random.default_rng(seed)
    muts_per_preset = max(1, int(mutations_per_preset))
    id_prefix = sample_id_prefix or config.instrument
    target_midi = int(config.audio_contract.target_midi_note)
    midi_lo = min(int(midi_min), int(midi_max))
    midi_hi = max(int(midi_min), int(midi_max))

    skipped_silent = 0
    written = 0
    max_attempts = max(num_samples * 3, num_samples + 100)
    attempts = 0

    current_preset_name = "init"
    current_preset_key = "init"
    base_params: dict[str, float] | None = None
    remaining_for_preset = 0
    active_presets = list(seed_presets)
    deck: list[Path] = []
    seen_clean_presets: set[str] = set()
    pending_clean_anchor = False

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

            # Load a new seed preset from a shuffled round-robin deck once every `mutations_per_preset` samples
            if base_params is None or remaining_for_preset <= 0:
                loaded_name = "init"
                loaded_key = "init"
                while active_presets:
                    if not deck:
                        order = rng.permutation(len(active_presets))
                        deck = [active_presets[int(i)] for i in order]
                    preset_path = deck.pop()
                    if host.load_preset(preset_path):
                        loaded_name = preset_path.name
                        loaded_key = _canonical_path_key(preset_path)
                        break
                    # Remove unsupported presets (e.g. legacy .fxp on Serum 2 VST3) so we don't retry them
                    active_presets = [p for p in active_presets if p != preset_path]
                    deck = [p for p in deck if p != preset_path]
                current_preset_name = loaded_name
                current_preset_key = loaded_key
                base_params = host.get_schema_params(config)
                remaining_for_preset = muts_per_preset
                pending_clean_anchor = bool(
                    include_clean_seeds and current_preset_key not in seen_clean_presets
                )

            if pending_clean_anchor:
                is_clean_seed = True
                pending_clean_anchor = False
                seen_clean_presets.add(current_preset_key)
                vst_vals, cont_targets, cat_targets = _clean_parameters_from_base(
                    base_params,
                    config=config,
                )
            else:
                is_clean_seed = False
                vst_vals, cont_targets, cat_targets = mutate_parameters(
                    base_params,
                    config=config,
                    rng=rng,
                    full_random_prob=full_random_prob,
                )
            host.set_schema_params(config, vst_vals)

            # Keep clean seed anchors at canonical C2; optionally augment mutated renders across bass register
            if not is_clean_seed and pitch_aug_prob > 0.0 and rng.random() < pitch_aug_prob:
                midi_note = int(rng.integers(midi_lo, midi_hi + 1))
            else:
                midi_note = target_midi

            if midi_note != target_midi:
                try:
                    audio = host.render_note(
                        contract=config.audio_contract,
                        midi_note=midi_note,
                        normalize=False,
                    )
                except TypeError:
                    midi_note = target_midi
                    audio = host.render_note(contract=config.audio_contract, normalize=False)
            else:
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

            # Keep clean seed anchors dry/uncorrupted; apply domain randomization only to mutated samples
            dr_meta: dict[str, Any] = {"applied": False}
            if not is_clean_seed and rng.random() < domain_rand_prob:
                audio, dr_meta = apply_domain_randomization(
                    audio, config.audio_contract.sample_rate, rng
                )

            sample_id = f"{id_prefix}_{written:06d}"
            sample_meta = {
                "sample_id": sample_id,
                "instrument": config.instrument,
                "seed_preset": current_preset_name,
                "is_clean_seed": is_clean_seed,
                "midi_note": int(midi_note),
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
    stagger_idx = int(worker_kwargs.get("stagger_idx", worker_id))
    split_name = str(worker_kwargs.get("split", "all"))
    # Stagger parallel Serum 2 startups so Windows/VS Code don't lock up
    time.sleep(stagger_idx * 0.4)

    config = SynthConfig.from_json(Path(worker_kwargs["config_path"]))
    host = SerumHost(
        vst_path=Path(worker_kwargs["vst_path"]),
        sample_rate=config.audio_contract.sample_rate,
        backend=worker_kwargs["backend"],
        plugin_name=worker_kwargs["plugin_name"],
    )
    seed_presets = [Path(p) for p in worker_kwargs["seed_presets"]]
    target_samples = int(worker_kwargs["num_samples"])
    shard_prefix = str(worker_kwargs.get("shard_prefix", f"shard_w{worker_id:02d}"))
    sample_id_prefix = str(
        worker_kwargs.get("sample_id_prefix", f"{config.instrument}_w{worker_id:02d}")
    )

    t0 = time.perf_counter()

    label = f"Worker {worker_id:02d}" if split_name == "all" else f"Worker {worker_id:02d}/{split_name}"

    def _log_progress(written_count: int, total_count: int, skipped_count: int) -> None:
        dt = time.perf_counter() - t0
        rate = written_count / max(dt, 1e-6)
        eta_min = ((total_count - written_count) / max(rate, 1e-6)) / 60.0
        print(
            f"  [{label}] {written_count}/{total_count} samples "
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
        shard_prefix=shard_prefix,
        sample_id_prefix=sample_id_prefix,
        show_progress=False,
        progress_interval=250,
        progress_callback=_log_progress,
        include_clean_seeds=bool(worker_kwargs.get("include_clean_seeds", False)),
        pitch_aug_prob=float(worker_kwargs.get("pitch_aug_prob", 0.0)),
        midi_min=int(worker_kwargs.get("midi_min", 28)),
        midi_max=int(worker_kwargs.get("midi_max", 43)),
    )
    elapsed = time.perf_counter() - t0
    return {
        "worker_id": worker_id,
        "split": split_name,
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
    extra_presets_dirs: Sequence[Path | str] | None = None,
    preset_manifest: Path | str | None = None,
) -> list[Path]:
    native_exts = {".serumpreset", ".vstpreset"}

    if preset_manifest is not None:
        seed_presets = load_preset_manifest(preset_manifest)
        if backend == "pedalboard" and seed_presets:
            native_presets = [p for p in seed_presets if p.suffix.lower() in native_exts]
            skipped = len(seed_presets) - len(native_presets)
            seed_presets = native_presets
            print(
                f"Seed presets ({backend}, manifest): using {len(seed_presets)} real "
                f".SerumPreset/.vstpreset files (skipped {skipped} non-native files)."
            )
        return seed_presets

    dirs: list[Path | str] = []
    if presets_dir is not None:
        dirs.append(presets_dir)
    if extra_presets_dirs:
        dirs.extend(d for d in extra_presets_dirs if d is not None)
    if not dirs:
        return []

    keywords = config.preset_filter_keywords if use_keyword_filter else None
    exclude_keywords = config.preset_exclude_keywords if use_keyword_filter else None
    seed_presets = discover_presets(
        dirs, keywords=keywords, exclude_keywords=exclude_keywords
    )
    if not seed_presets and use_keyword_filter:
        seed_presets = discover_presets(
            dirs, keywords=None, exclude_keywords=exclude_keywords
        )

    if backend == "pedalboard" and seed_presets:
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
            all_presets = discover_presets(dirs, keywords=None)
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
    train_shards: list[Path] | None = None,
    val_shards: list[Path] | None = None,
    num_train_seed_presets: int | None = None,
    num_val_seed_presets: int | None = None,
    preset_disjoint_split: bool = False,
    include_clean_seeds: bool = False,
    pitch_aug_prob: float = 0.0,
    midi_min: int = 28,
    midi_max: int = 43,
) -> Path:
    manifest_path = out_dir / "manifest.json"
    manifest: dict[str, Any] = {
        "schema_version": config.schema_version,
        "instrument": config.instrument,
        "total_samples": written,
        "skipped_silent": skipped_silent,
        "samples_per_shard": samples_per_shard,
        "mutations_per_preset": mutations_per_preset,
        "num_seed_presets": num_seed_presets,
        "include_clean_seeds": bool(include_clean_seeds),
        "pitch_aug_prob": float(pitch_aug_prob),
        "midi_min": int(midi_min),
        "midi_max": int(midi_max),
        "preset_disjoint_split": bool(preset_disjoint_split),
        "shards": [p.name for p in shard_paths],
        "config": config.to_dict(),
    }
    if preset_disjoint_split and train_shards is not None and val_shards is not None:
        manifest["train_shards"] = [p.name for p in train_shards]
        manifest["val_shards"] = [p.name for p in val_shards]
        manifest["num_train_seed_presets"] = int(num_train_seed_presets or 0)
        manifest["num_val_seed_presets"] = int(num_val_seed_presets or 0)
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
    extra_presets_dirs: Sequence[Path | str] | None = None,
    preset_manifest: Path | str | None = None,
    val_preset_fraction: float = 0.0,
    include_clean_seeds: bool = False,
    pitch_aug_prob: float = 0.0,
    midi_min: int = 28,
    midi_max: int = 43,
) -> DatasetGenStats:
    """Generate a sharded FLAC + parameter dataset using a single Serum 2 host."""
    if not (0.0 <= val_preset_fraction < 1.0):
        raise ValueError(
            f"val_preset_fraction must be in [0.0, 1.0), got {val_preset_fraction}"
        )

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    backend: SynthBackend = getattr(host, "backend", "pedalboard")
    seed_presets = _resolve_seed_presets(
        presets_dir,
        config,
        use_keyword_filter,
        backend=backend,
        extra_presets_dirs=extra_presets_dirs,
        preset_manifest=preset_manifest,
    )

    train_presets: list[Path] = []
    val_presets: list[Path] = []
    preset_disjoint = False
    if val_preset_fraction > 0.0 and len(seed_presets) >= 2:
        parent_groups = _load_preset_parent_groups(seed_presets, preset_manifest)
        train_presets, val_presets = split_presets_by_group(
            seed_presets,
            parent_groups=parent_groups,
            val_fraction=val_preset_fraction,
            seed=seed,
        )
        preset_disjoint = bool(train_presets and val_presets)
        if not preset_disjoint:
            print(
                f"Warning: val_preset_fraction={val_preset_fraction} requested, but fewer than "
                "2 distinct preset parent groups were found; generating a single unsplit shard set."
            )

    t0 = time.perf_counter()
    train_shards: list[Path] | None = None
    val_shards: list[Path] | None = None
    if preset_disjoint:
        if num_samples >= 2:
            val_samples = max(1, int(round(num_samples * val_preset_fraction)))
            val_samples = min(val_samples, num_samples - 1)
            train_samples = num_samples - val_samples
        else:
            val_samples = 1
            train_samples = 1

        print(
            f"Preset-disjoint split: train={len(train_presets)} presets ({train_samples} samples) | "
            f"val={len(val_presets)} presets ({val_samples} samples)"
        )
        train_written, train_skipped, train_shards = _run_generation_loop(
            host=host,
            config=config,
            out_dir=out_dir,
            seed_presets=train_presets,
            num_samples=train_samples,
            samples_per_shard=samples_per_shard,
            mutations_per_preset=mutations_per_preset,
            domain_rand_prob=domain_rand_prob,
            full_random_prob=full_random_prob,
            min_rms=min_rms,
            seed=seed,
            shard_prefix="train_shard",
            sample_id_prefix=f"{config.instrument}_train",
            show_progress=True,
            include_clean_seeds=include_clean_seeds,
            pitch_aug_prob=pitch_aug_prob,
            midi_min=midi_min,
            midi_max=midi_max,
        )
        val_written, val_skipped, val_shards = _run_generation_loop(
            host=host,
            config=config,
            out_dir=out_dir,
            seed_presets=val_presets,
            num_samples=val_samples,
            samples_per_shard=samples_per_shard,
            mutations_per_preset=mutations_per_preset,
            domain_rand_prob=domain_rand_prob,
            full_random_prob=full_random_prob,
            min_rms=min_rms,
            seed=seed + 999983,
            shard_prefix="val_shard",
            sample_id_prefix=f"{config.instrument}_val",
            show_progress=True,
            include_clean_seeds=include_clean_seeds,
            pitch_aug_prob=pitch_aug_prob,
            midi_min=midi_min,
            midi_max=midi_max,
        )
        written = train_written + val_written
        skipped_silent = train_skipped + val_skipped
        train_shards = sorted(train_shards, key=lambda p: p.name)
        val_shards = sorted(val_shards, key=lambda p: p.name)
        shard_paths = sorted(train_shards + val_shards, key=lambda p: p.name)
    else:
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
            include_clean_seeds=include_clean_seeds,
            pitch_aug_prob=pitch_aug_prob,
            midi_min=midi_min,
            midi_max=midi_max,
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
        train_shards=train_shards,
        val_shards=val_shards,
        num_train_seed_presets=len(train_presets) if preset_disjoint else None,
        num_val_seed_presets=len(val_presets) if preset_disjoint else None,
        preset_disjoint_split=preset_disjoint,
        include_clean_seeds=include_clean_seeds,
        pitch_aug_prob=pitch_aug_prob,
        midi_min=midi_min,
        midi_max=midi_max,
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
    extra_presets_dirs: Sequence[Path | str] | None = None,
    preset_manifest: Path | str | None = None,
    val_preset_fraction: float = 0.0,
    include_clean_seeds: bool = False,
    pitch_aug_prob: float = 0.0,
    midi_min: int = 28,
    midi_max: int = 43,
) -> DatasetGenStats:
    """Generate sharded FLAC datasets across multiple parallel Serum 2 worker processes."""
    if not (0.0 <= val_preset_fraction < 1.0):
        raise ValueError(
            f"val_preset_fraction must be in [0.0, 1.0), got {val_preset_fraction}"
        )

    cfg_path = Path(config_path)
    config = SynthConfig.from_json(cfg_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seed_presets = _resolve_seed_presets(
        presets_dir,
        config,
        use_keyword_filter,
        backend=backend,
        extra_presets_dirs=extra_presets_dirs,
        preset_manifest=preset_manifest,
    )

    train_presets: list[Path] = []
    val_presets: list[Path] = []
    preset_disjoint = False
    if val_preset_fraction > 0.0 and len(seed_presets) >= 2:
        parent_groups = _load_preset_parent_groups(seed_presets, preset_manifest)
        train_presets, val_presets = split_presets_by_group(
            seed_presets,
            parent_groups=parent_groups,
            val_fraction=val_preset_fraction,
            seed=seed,
        )
        preset_disjoint = bool(train_presets and val_presets)
        if not preset_disjoint:
            print(
                f"Warning: val_preset_fraction={val_preset_fraction} requested, but fewer than "
                "2 distinct preset parent groups were found; generating a single unsplit shard set."
            )

    num_workers = max(1, min(int(workers), max(num_samples, 1)))
    worker_payloads: list[dict[str, Any]] = []

    if preset_disjoint:
        if num_samples >= 2:
            val_samples = max(1, int(round(num_samples * val_preset_fraction)))
            val_samples = min(val_samples, num_samples - 1)
            train_samples = num_samples - val_samples
        else:
            val_samples = 1
            train_samples = 1

        if num_workers >= 2:
            num_val_workers = max(1, int(round(num_workers * val_preset_fraction)))
            num_val_workers = min(num_val_workers, num_workers - 1, val_samples)
            num_train_workers = min(num_workers - num_val_workers, train_samples)
            pool_size = num_train_workers + num_val_workers
        else:
            num_train_workers = 1
            num_val_workers = 1
            pool_size = 1

        train_partitions = _partition_presets_for_workers(
            train_presets, num_train_workers, seed=seed + 17
        )
        val_partitions = _partition_presets_for_workers(
            val_presets, num_val_workers, seed=seed + 31
        )

        t_base, t_rem = divmod(train_samples, num_train_workers)
        for i in range(num_train_workers):
            count = t_base + (1 if i < t_rem else 0)
            worker_payloads.append(
                {
                    "worker_id": i,
                    "stagger_idx": i,
                    "split": "train",
                    "shard_prefix": f"train_w{i:02d}",
                    "sample_id_prefix": f"{config.instrument}_train_w{i:02d}",
                    "config_path": str(cfg_path),
                    "vst_path": str(vst_path),
                    "plugin_name": plugin_name,
                    "backend": backend,
                    "output_dir": str(out_dir),
                    "seed_presets": [str(p) for p in train_partitions[i]],
                    "num_samples": count,
                    "samples_per_shard": samples_per_shard,
                    "mutations_per_preset": mutations_per_preset,
                    "domain_rand_prob": domain_rand_prob,
                    "full_random_prob": full_random_prob,
                    "min_rms": min_rms,
                    "seed": seed + i * 100003,
                    "include_clean_seeds": include_clean_seeds,
                    "pitch_aug_prob": pitch_aug_prob,
                    "midi_min": midi_min,
                    "midi_max": midi_max,
                }
            )

        v_base, v_rem = divmod(val_samples, num_val_workers)
        for j in range(num_val_workers):
            count = v_base + (1 if j < v_rem else 0)
            global_idx = num_train_workers + j
            worker_payloads.append(
                {
                    "worker_id": j,
                    "stagger_idx": global_idx,
                    "split": "val",
                    "shard_prefix": f"val_w{j:02d}",
                    "sample_id_prefix": f"{config.instrument}_val_w{j:02d}",
                    "config_path": str(cfg_path),
                    "vst_path": str(vst_path),
                    "plugin_name": plugin_name,
                    "backend": backend,
                    "output_dir": str(out_dir),
                    "seed_presets": [str(p) for p in val_partitions[j]],
                    "num_samples": count,
                    "samples_per_shard": samples_per_shard,
                    "mutations_per_preset": mutations_per_preset,
                    "domain_rand_prob": domain_rand_prob,
                    "full_random_prob": full_random_prob,
                    "min_rms": min_rms,
                    "seed": seed + global_idx * 100003 + 999983,
                    "include_clean_seeds": include_clean_seeds,
                    "pitch_aug_prob": pitch_aug_prob,
                    "midi_min": midi_min,
                    "midi_max": midi_max,
                }
            )

        print(
            f"Spawning {pool_size} parallel Serum 2 workers "
            f"(preset-disjoint: {num_train_workers} train [{len(train_presets)} presets, {train_samples} samples] + "
            f"{num_val_workers} val [{len(val_presets)} presets, {val_samples} samples], "
            f"mutations_per_preset={mutations_per_preset})..."
        )
    else:
        pool_size = num_workers
        base_count, remainder = divmod(num_samples, num_workers)
        preset_partitions = _partition_presets_for_workers(
            seed_presets, num_workers, seed=seed + 17
        )
        for w_idx in range(num_workers):
            count = base_count + (1 if w_idx < remainder else 0)
            worker_payloads.append(
                {
                    "worker_id": w_idx,
                    "stagger_idx": w_idx,
                    "split": "all",
                    "shard_prefix": f"shard_w{w_idx:02d}",
                    "sample_id_prefix": f"{config.instrument}_w{w_idx:02d}",
                    "config_path": str(cfg_path),
                    "vst_path": str(vst_path),
                    "plugin_name": plugin_name,
                    "backend": backend,
                    "output_dir": str(out_dir),
                    "seed_presets": [str(p) for p in preset_partitions[w_idx]],
                    "num_samples": count,
                    "samples_per_shard": samples_per_shard,
                    "mutations_per_preset": mutations_per_preset,
                    "domain_rand_prob": domain_rand_prob,
                    "full_random_prob": full_random_prob,
                    "min_rms": min_rms,
                    "seed": seed + w_idx * 100003,
                    "include_clean_seeds": include_clean_seeds,
                    "pitch_aug_prob": pitch_aug_prob,
                    "midi_min": midi_min,
                    "midi_max": midi_max,
                }
            )
        print(
            f"Spawning {num_workers} parallel Serum 2 workers "
            f"(mutations_per_preset={mutations_per_preset}, total_target={num_samples})..."
        )

    t0 = time.perf_counter()
    ctx = multiprocessing.get_context("spawn")
    all_shards: list[Path] = []
    train_shards_list: list[Path] = []
    val_shards_list: list[Path] = []
    total_written = 0
    total_skipped = 0

    with ProcessPoolExecutor(max_workers=pool_size, mp_context=ctx) as pool:
        futures = [pool.submit(_worker_entry, payload) for payload in worker_payloads]
        for fut in as_completed(futures):
            res = fut.result()
            total_written += int(res["written"])
            total_skipped += int(res["skipped_silent"])
            res_shards = [Path(p) for p in res["shard_paths"]]
            all_shards.extend(res_shards)
            if res.get("split") == "train":
                train_shards_list.extend(res_shards)
            elif res.get("split") == "val":
                val_shards_list.extend(res_shards)
            w_rate = res["written"] / max(res["elapsed_sec"], 1e-6)
            split_tag = f" ({res['split']})" if res.get("split", "all") != "all" else ""
            print(
                f"  Worker {res['worker_id']:02d}{split_tag} finished: "
                f"{res['written']} samples in {res['elapsed_sec']:.1f}s ({w_rate:.1f} samples/s)"
            )

    all_shards.sort(key=lambda p: p.name)
    train_shards_list.sort(key=lambda p: p.name)
    val_shards_list.sort(key=lambda p: p.name)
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
        train_shards=train_shards_list if preset_disjoint else None,
        val_shards=val_shards_list if preset_disjoint else None,
        num_train_seed_presets=len(train_presets) if preset_disjoint else None,
        num_val_seed_presets=len(val_presets) if preset_disjoint else None,
        preset_disjoint_split=preset_disjoint,
        include_clean_seeds=include_clean_seeds,
        pitch_aug_prob=pitch_aug_prob,
        midi_min=midi_min,
        midi_max=midi_max,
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
    parser.add_argument(
        "--extra-presets-dir",
        action="append",
        type=Path,
        default=None,
        help="Additional preset directory to scan recursively (may be passed multiple times).",
    )
    parser.add_argument(
        "--preset-manifest",
        type=Path,
        default=None,
        help="Optional JSON preset catalog/manifest (e.g. from expand_presets.py).",
    )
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
    parser.add_argument(
        "--val-preset-fraction",
        type=float,
        default=0.0,
        help="Fraction of seed preset parent groups held out into disjoint val_*.tar shards (0.0 disables).",
    )
    parser.add_argument(
        "--include-clean-seeds",
        action="store_true",
        help="Include one unmutated dry C2 anchor render per unique seed preset.",
    )
    parser.add_argument(
        "--pitch-aug-prob",
        type=float,
        default=0.0,
        help="Probability of rendering mutated samples at a random bass MIDI note in [midi-min, midi-max].",
    )
    parser.add_argument(
        "--midi-min",
        type=int,
        default=28,
        help="Minimum MIDI note for bass-register pitch augmentation (default: 28 / E1).",
    )
    parser.add_argument(
        "--midi-max",
        type=int,
        default=43,
        help="Maximum MIDI note for bass-register pitch augmentation (default: 43 / G2).",
    )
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
            extra_presets_dirs=args.extra_presets_dir,
            preset_manifest=args.preset_manifest,
            val_preset_fraction=args.val_preset_fraction,
            include_clean_seeds=args.include_clean_seeds,
            pitch_aug_prob=args.pitch_aug_prob,
            midi_min=args.midi_min,
            midi_max=args.midi_max,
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
            extra_presets_dirs=args.extra_presets_dir,
            preset_manifest=args.preset_manifest,
            val_preset_fraction=args.val_preset_fraction,
            include_clean_seeds=args.include_clean_seeds,
            pitch_aug_prob=args.pitch_aug_prob,
            midi_min=args.midi_min,
            midi_max=args.midi_max,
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
