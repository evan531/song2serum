"""Parallel Serum-2-verified native `.SerumPreset` library expansion engine.

Expands a real native Serum 2 bass preset library into a rich, acoustically
deduplicated catalog of native `.SerumPreset` files via three stages:

  - Stage A (Real Seed Discovery & Screening):
    Audits explicit bass `.SerumPreset` files and optionally screens non-excluded
    synth presets using `evaluate_bass_audio_quality()` to discover genuinely
    bass-capable synths, computing `AcousticAudioEmbedder` embeddings for all seeds.
  - Stage B (Native CBOR Module Hybridization & Sound-Design Diversification):
    Generates balanced hybrid presets across five recipes (`fx_swap`, `filter_swap`,
    `osc_swap`, `dual_swap`, `macro_knob_variant`, plus gentle macro/knob nudges
    on 45% of CBOR swaps), renders each through Serum 2 at C2, verifies bass audio
    quality, deduplicates against existing embeddings, and exports native
    `.SerumPreset` files directly from Serum 2's serialized state.
  - Stage C (Global Cross-Worker Acoustic Deduplication & Catalog Export):
    Performs global cosine-similarity deduplication across all workers, unlinks
    cross-worker near-duplicates and excess files, writes `catalog.json`, and
    optionally saves a ready-to-use acoustic `PresetIndex` `.npz` directly from
    the already-computed embeddings.

CLI usage:
    python -m src.synth.expand_presets --workers 6 --target-hybrids 1500 \\
        --save-acoustic-index data/preset_index_acoustic.npz
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
import json
import math
import multiprocessing
from pathlib import Path
import re
import tempfile
import time
from typing import Any, Literal, Sequence

import numpy as np
import torch

from src.audio.normalize import pad_or_trim, peak_normalize, to_mono_float32
from src.config import AudioContract, DEFAULT_CONFIG_PATH, EnvSettings, SynthConfig
from src.model.acoustic_encoder import AcousticAudioEmbedder
from src.synth.host import (
    SerumHost,
    SynthBackend,
    discover_presets,
    evaluate_bass_audio_quality,
)
from src.synth.preset_index import (
    PresetIndex,
    _contract_from_dict,
    _contract_to_dict,
    _l2_normalize_rows,
)
from src.synth.refine import _get_active_continuous_specs, _get_active_extra_specs
from src.synth.serum_preset import crossover_serumpresets, read_xfer_json_header

HYBRID_AUTHOR = "song2serum Hybridizer"
HYBRID_PREFIX = "HYB_"

RECIPE_NAMES: tuple[str, ...] = (
    "fx_swap",
    "filter_swap",
    "osc_swap",
    "dual_swap",
    "macro_knob_variant",
)
RECIPE_WEIGHTS: tuple[float, ...] = (0.30, 0.20, 0.20, 0.10, 0.20)
_RECIPE_TAGS: dict[str, str] = {
    "fx_swap": "FX",
    "filter_swap": "FLT",
    "osc_swap": "OSC",
    "dual_swap": "DUAL",
    "macro_knob_variant": "VAR",
}
_CBOR_SWAP_RECIPES: frozenset[str] = frozenset(
    {"fx_swap", "filter_swap", "osc_swap", "dual_swap"}
)
_HYB_SEQ_RE = re.compile(r"^HYB_(?:W\d+_)?(\d+)", re.IGNORECASE)

# Non-bass Factory/pack categories excluded during Stage A `other_synth` screening
_NON_BASS_SYNTH_EXCLUDE_KEYWORDS: tuple[str, ...] = (
    "pad",
    "pd -",
    "pd_",
    "keys",
    "ky -",
    "ky_",
    "piano",
    "pn -",
    "pn_",
    "ep -",
    "ep_",
    "organ",
    "or -",
    "or_",
    "chord",
    "ch -",
    "ch_",
    "bell",
    "bl -",
    "bl_",
    "chime",
    "choir",
    "string",
    "flute",
    "guitar",
    "brass",
    "wind",
    "mallet",
    "harp",
    "gen -",
    "gen_",
    "init -",
    "template",
    "arp",
    "seq",
)

# Engine modes whose internal audio/multisample/spectral buffers are unsafe for cross-mode CBOR splicing
_UNSAFE_CROSSOVER_TAGS: frozenset[str] = frozenset(
    {"multisample", "granular", "spectral", "sample", "clip"}
)

_CBOR_NUDGE_PROB = 0.45
_CBOR_NUDGE_SIGMA = 0.12
_ENV1_ATTACK_MAX = 0.15
_SYNTH_MIN_ACTIVE_SEC = 0.18
_HYBRID_MIN_ACTIVE_SEC = 0.15
_REAL_BASS_PARENT_WEIGHT = 0.85
_MAX_WORKER_RESPAWNS = 4
_CHECKPOINT_EVERY = 10


@dataclass
class PresetExpansionResult:
    """Summary returned by `expand_preset_library()`."""

    catalog_path: Path
    catalog: dict[str, Any]
    real_bass_presets: list[Path]
    bass_capable_synth_presets: list[Path]
    hybrid_presets: list[Path]
    all_presets: list[Path]
    stats: dict[str, Any]
    acoustic_index_path: Path | None = None


def _resolve_str(path: Path | str) -> str:
    p = Path(path)
    try:
        return str(p.resolve())
    except OSError:
        return str(p)


def _path_key(path: Path | str) -> str:
    return _resolve_str(path).lower()


def _is_inside_dir(path: Path, directory: Path) -> bool:
    try:
        path.resolve().relative_to(directory.resolve())
        return True
    except (ValueError, OSError):
        return False


def _is_generated_hybrid_file(path: Path) -> bool:
    return (
        path.is_file()
        and path.name.upper().startswith(HYBRID_PREFIX)
        and path.suffix.lower() == ".serumpreset"
    )


def _list_existing_hybrids(output_dir: Path) -> list[Path]:
    if not output_dir.exists():
        return []
    files = [p for p in output_dir.iterdir() if _is_generated_hybrid_file(p)]
    files.sort(key=lambda p: p.name.lower())
    return files


def _next_hybrid_seq(existing_hybrids: Sequence[Path]) -> int:
    max_seq = 0
    for p in existing_hybrids:
        m = _HYB_SEQ_RE.match(p.stem)
        if m:
            max_seq = max(max_seq, int(m.group(1)))
    return max(max_seq, len(existing_hybrids)) + 1


def _is_crossover_safe_preset(path: Path | str, max_bytes: int) -> bool:
    """Return True if a `.SerumPreset` is safe for fast CBOR module hybridization.

    Rejects oversized embedded-sample files (> `max_bytes`) and presets whose
    `XferJson` header tags indicate Multisample, Granular, Spectral, Sample, or Clip
    oscillator modes (which can conflict across CBOR swaps or bloat memory/CPU).
    """
    p = Path(path)
    try:
        if max_bytes > 0 and p.stat().st_size > max_bytes:
            return False
    except OSError:
        return False

    hdr = read_xfer_json_header(p)
    if hdr is None:
        return True
    tags = hdr.get("tags") or []
    if isinstance(tags, str):
        tags = [tags]
    lower_tags = {str(t).strip().lower() for t in tags}
    return not bool(lower_tags & _UNSAFE_CROSSOVER_TAGS)


def _render_raw_note(host: Any, contract: AudioContract) -> np.ndarray:
    try:
        raw = host.render_note(contract=contract, normalize=False)
    except TypeError:
        raw = host.render_note(contract=contract)
    return pad_or_trim(to_mono_float32(raw), contract.num_samples)


def _load_preset_bytes_into_host(
    host: Any,
    preset_bytes: bytes,
    scratch_path: Path,
) -> bool:
    """Load `.SerumPreset` bytes into `host`, falling back to temp file + `load_preset`."""
    loader = getattr(host, "load_preset_bytes", None)
    if callable(loader):
        try:
            return bool(loader(preset_bytes))
        except Exception:
            return False

    try:
        scratch_path.write_bytes(preset_bytes)
        return bool(host.load_preset(scratch_path))
    except Exception:
        return False
    finally:
        try:
            scratch_path.unlink(missing_ok=True)
        except OSError:
            pass


def _export_hybrid_bytes(
    host: Any,
    fallback_bytes: bytes,
    preset_name: str,
    author: str,
    description: str,
    sample_rate: int,
) -> bytes | None:
    """Export current Serum 2 state to `.SerumPreset` bytes, with mock-host fallback."""
    exporter = getattr(host, "export_current_serumpreset_bytes", None)
    if callable(exporter):
        try:
            return bytes(
                exporter(
                    preset_name=preset_name,
                    author=author,
                    description=description,
                    sample_rate=sample_rate,
                )
            )
        except Exception:
            return None
    return fallback_bytes


class _BoundedBytesCache:
    """Small LRU byte cache for seed `.SerumPreset` files to keep worker RAM bounded."""

    def __init__(self, max_entries: int = 128, max_file_bytes: int = 2 * 1024 * 1024) -> None:
        self._max_entries = max(1, int(max_entries))
        self._max_file_bytes = max(1, int(max_file_bytes))
        self._cache: OrderedDict[str, bytes] = OrderedDict()

    def get(self, path_str: str) -> bytes:
        cached = self._cache.get(path_str)
        if cached is not None:
            self._cache.move_to_end(path_str)
            return cached
        data = Path(path_str).read_bytes()
        if len(data) <= self._max_file_bytes:
            self._cache[path_str] = data
            if len(self._cache) > self._max_entries:
                self._cache.popitem(last=False)
        return data


def _perturb_host_knobs(
    host: Any,
    config: SynthConfig,
    rng: np.random.Generator,
    mode: Literal["variant", "nudge"],
    nudge_sigma: float = _CBOR_NUDGE_SIGMA,
) -> tuple[int, int]:
    """Perturb active continuous schema knobs and active Serum 2 extra controls.

    Respects `gated_by` and live VST3 parameter availability via
    `refine._get_active_continuous_specs` and `refine._get_active_extra_specs`,
    and keeps `env1_attack <= 0.15` so bass attacks stay punchy.
    """
    if not (
        callable(getattr(host, "get_schema_params", None))
        and callable(getattr(host, "set_schema_params", None))
    ):
        return 0, 0

    cur_params = {k: float(v) for k, v in host.get_schema_params(config).items()}
    schema_active = _get_active_continuous_specs(host, config, cur_params)
    extra_specs, extra_vals = _get_active_extra_specs(host)

    updated_params = dict(cur_params)
    perturbed_schema = 0
    perturbed_extra = 0

    if schema_active:
        n_schema = len(schema_active)
        if mode == "variant":
            frac = float(rng.uniform(0.35, 0.70))
            k_schema = max(min(2, n_schema), min(n_schema, int(round(frac * n_schema))))
        else:
            frac = float(rng.uniform(0.25, 0.50))
            k_schema = max(1, min(n_schema, int(round(frac * n_schema))))

        chosen_indices = rng.choice(n_schema, size=k_schema, replace=False)
        for idx in chosen_indices:
            spec = schema_active[int(idx)]
            lo, hi = spec.value_range
            if spec.name == "env1_attack":
                hi = min(hi, _ENV1_ATTACK_MAX)
            span = hi - lo
            if span <= 1e-9:
                continue

            cur_val = float(np.clip(cur_params.get(spec.name, 0.5 * (lo + hi)), lo, hi))
            sigma = (
                max(float(spec.mutation_sigma), 0.18)
                if mode == "variant"
                else float(nudge_sigma)
            )
            delta = float(rng.normal(0.0, sigma * span))
            new_val = float(np.clip(cur_val + delta, lo, hi))
            if abs(new_val - cur_val) < 1e-6 and abs(delta) >= 1e-6:
                new_val = float(np.clip(cur_val - delta, lo, hi))
            updated_params[spec.name] = new_val
            perturbed_schema += 1

    # Always keep env1_attack <= 0.15 when perturbing knobs
    if "env1_attack" in updated_params and updated_params["env1_attack"] > _ENV1_ATTACK_MAX:
        updated_params["env1_attack"] = float(_ENV1_ATTACK_MAX)

    if perturbed_schema > 0 or (
        "env1_attack" in cur_params
        and updated_params.get("env1_attack", 0.0) != cur_params["env1_attack"]
    ):
        host.set_schema_params(config, updated_params)

    if extra_specs and callable(getattr(host, "set_param", None)):
        n_extra = len(extra_specs)
        if mode == "variant":
            frac_ex = float(rng.uniform(0.35, 0.70))
            sigma_ex = 0.25
        else:
            frac_ex = float(rng.uniform(0.25, 0.50))
            sigma_ex = float(nudge_sigma)
        k_ex = max(1, min(n_extra, int(round(frac_ex * n_extra))))
        chosen_extra = rng.choice(n_extra, size=k_ex, replace=False)
        for idx in chosen_extra:
            spec = extra_specs[int(idx)]
            lo, hi = spec.value_range
            span = hi - lo
            if span <= 1e-9:
                continue
            cur_val = float(np.clip(extra_vals.get(spec.name, 0.5 * (lo + hi)), lo, hi))
            delta = float(rng.normal(0.0, sigma_ex * span))
            new_val = float(np.clip(cur_val + delta, lo, hi))
            if abs(new_val - cur_val) < 1e-6 and abs(delta) >= 1e-6:
                new_val = float(np.clip(cur_val - delta, lo, hi))
            try:
                host.set_param(spec, new_val)
                perturbed_extra += 1
            except Exception:
                continue

    return perturbed_schema, perturbed_extra


def _screen_seed_items(
    host: Any,
    items: Sequence[tuple[str, str]],
    contract: AudioContract,
    min_rms: float,
    synth_min_low_ratio: float,
    worker_id: int = 0,
    verbose: bool = True,
) -> dict[str, Any]:
    """Screen candidate real seeds (and optional existing hybrids) using an active host."""
    ac_embedder = AcousticAudioEmbedder(
        sample_rate=contract.sample_rate,
        duration_sec=contract.duration_sec,
    )

    real_bass_paths: list[str] = []
    real_bass_embs: list[np.ndarray] = []
    synth_paths: list[str] = []
    synth_embs: list[np.ndarray] = []
    existing_hyb_paths: list[str] = []
    existing_hyb_embs: list[np.ndarray] = []

    skipped_load = 0
    skipped_invalid = 0
    skipped_silent = 0
    rejected_non_bass_synth = 0

    t0 = time.perf_counter()
    total = len(items)
    for idx, (path_str, category) in enumerate(items, start=1):
        preset_path = Path(path_str)
        try:
            loaded_ok = bool(host.load_preset(preset_path))
        except Exception:
            loaded_ok = False
        if not loaded_ok:
            skipped_load += 1
            continue

        try:
            mono = _render_raw_note(host, contract)
        except Exception:
            skipped_invalid += 1
            continue

        if mono.size == 0 or not np.all(np.isfinite(mono)):
            skipped_invalid += 1
            continue

        resolved = _resolve_str(preset_path)
        if category == "other_synth":
            ok, metrics = evaluate_bass_audio_quality(
                mono,
                sample_rate=contract.sample_rate,
                min_rms=min_rms,
                min_low_energy_ratio=synth_min_low_ratio,
                min_active_sec=_SYNTH_MIN_ACTIVE_SEC,
            )
            if not ok:
                if metrics["rms"] < min_rms:
                    skipped_silent += 1
                else:
                    rejected_non_bass_synth += 1
                continue
            norm_audio, _ = peak_normalize(mono, target_peak=0.99)
            emb = ac_embedder.encode([norm_audio], sample_rate=contract.sample_rate)[0]
            synth_paths.append(resolved)
            synth_embs.append(emb)
        else:
            rms = float(np.sqrt(np.mean(np.square(mono, dtype=np.float64))))
            if rms < min_rms:
                skipped_silent += 1
                continue
            norm_audio, _ = peak_normalize(mono, target_peak=0.99)
            emb = ac_embedder.encode([norm_audio], sample_rate=contract.sample_rate)[0]
            if category == "existing_hybrid":
                existing_hyb_paths.append(resolved)
                existing_hyb_embs.append(emb)
            else:
                real_bass_paths.append(resolved)
                real_bass_embs.append(emb)

        if verbose and idx % 50 == 0:
            elapsed = time.perf_counter() - t0
            rate = idx / max(elapsed, 1e-6)
            print(
                f"  [Stage A | Worker {worker_id:02d}] {idx}/{total} screened "
                f"(bass={len(real_bass_paths)}, synths={len(synth_paths)}, {rate:.1f}/s)",
                flush=True,
            )

    def _stack(embs: list[np.ndarray]) -> np.ndarray:
        return (
            np.stack(embs, axis=0).astype(np.float32)
            if embs
            else np.empty((0, 0), dtype=np.float32)
        )

    return {
        "worker_id": worker_id,
        "real_bass_paths": real_bass_paths,
        "real_bass_embeddings": _stack(real_bass_embs),
        "synth_paths": synth_paths,
        "synth_embeddings": _stack(synth_embs),
        "existing_hyb_paths": existing_hyb_paths,
        "existing_hyb_embeddings": _stack(existing_hyb_embs),
        "skipped_load": skipped_load,
        "skipped_invalid": skipped_invalid,
        "skipped_silent": skipped_silent,
        "rejected_non_bass_synth": rejected_non_bass_synth,
        "elapsed_sec": time.perf_counter() - t0,
    }


def _screen_seeds_worker(payload: dict[str, Any]) -> dict[str, Any]:
    """Top-level Windows spawn-safe Stage A worker."""
    torch.set_num_threads(1)
    worker_id = int(payload["worker_id"])
    if worker_id > 0:
        time.sleep(worker_id * 0.4)

    contract = _contract_from_dict(payload["audio_contract"])
    host = SerumHost(
        vst_path=Path(payload["vst_path"]),
        sample_rate=contract.sample_rate,
        backend=payload["backend"],
        plugin_name=payload["plugin_name"],
    )
    return _screen_seed_items(
        host=host,
        items=payload["items"],
        contract=contract,
        min_rms=float(payload["min_rms"]),
        synth_min_low_ratio=float(payload["synth_min_low_ratio"]),
        worker_id=worker_id,
        verbose=True,
    )


def _save_worker_checkpoint(
    ckpt_dir: Path,
    worker_id: int,
    accepted_paths: list[str],
    accepted_embs: list[np.ndarray],
    accepted_meta: list[dict[str, Any]],
    attempts: int,
    rejected_load_or_cbor: int,
    rejected_quality: int,
    rejected_duplicate: int,
    failed_export: int,
    elapsed_sec: float,
    emb_dim: int,
) -> None:
    """Atomically persist incremental Stage B worker progress so VST3 crashes lose minimal work."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    emb_arr = (
        np.stack(accepted_embs, axis=0).astype(np.float32)
        if accepted_embs
        else np.empty((0, emb_dim), dtype=np.float32)
    )
    emb_path = ckpt_dir / "embeddings.npy"
    emb_tmp = ckpt_dir / "embeddings.tmp.npy"
    np.save(emb_tmp, emb_arr)
    emb_tmp.replace(emb_path)

    meta_payload = {
        "worker_id": worker_id,
        "accepted_paths": accepted_paths,
        "accepted_metadata": accepted_meta,
        "attempts": attempts,
        "rejected_load_or_cbor": rejected_load_or_cbor,
        "rejected_quality": rejected_quality,
        "rejected_duplicate": rejected_duplicate,
        "failed_export": failed_export,
        "elapsed_sec": elapsed_sec,
    }
    meta_path = ckpt_dir / "state.json"
    meta_tmp = ckpt_dir / "state.tmp.json"
    meta_tmp.write_text(json.dumps(meta_payload), encoding="utf-8")
    meta_tmp.replace(meta_path)


def _load_worker_checkpoint(ckpt_dir: Path, emb_dim: int) -> dict[str, Any] | None:
    """Load saved incremental checkpoint from a finished or crashed Stage B worker."""
    meta_path = ckpt_dir / "state.json"
    emb_path = ckpt_dir / "embeddings.npy"
    if not meta_path.is_file() or not emb_path.is_file():
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        embs = np.load(emb_path, allow_pickle=False).astype(np.float32, copy=False)
    except Exception:
        return None
    paths = list(meta.get("accepted_paths", []))
    metas = list(meta.get("accepted_metadata", []))
    n = min(len(paths), len(metas), int(embs.shape[0]) if embs.ndim == 2 else 0)
    # Keep only entries whose exported .SerumPreset file actually exists on disk
    valid_idx = [i for i in range(n) if Path(paths[i]).is_file()]
    meta["accepted_paths"] = [paths[i] for i in valid_idx]
    meta["accepted_metadata"] = [metas[i] for i in valid_idx]
    meta["accepted_embeddings"] = (
        embs[valid_idx] if valid_idx else np.empty((0, emb_dim), dtype=np.float32)
    )
    return meta


def _generate_hybrids_on_host(
    host: Any,
    config: SynthConfig,
    seed_paths: Sequence[str],
    baseline_embeddings: np.ndarray,
    output_dir: Path,
    worker_id: int,
    worker_target: int,
    max_attempts: int,
    start_seq: int,
    min_rms: float,
    hybrid_min_low_ratio: float,
    dedup_threshold: float,
    worker_seed: int,
    verbose: bool = True,
    seed_weights: Sequence[float] | None = None,
    checkpoint_dir: Path | None = None,
) -> dict[str, Any]:
    """Run Stage B hybrid synthesis, acoustic screening, local dedup, and export."""
    contract = config.audio_contract
    ac_embedder = AcousticAudioEmbedder(
        sample_rate=contract.sample_rate,
        duration_sec=contract.duration_sec,
    )
    rng = np.random.default_rng(int(worker_seed))
    bytes_cache = _BoundedBytesCache()
    output_dir.mkdir(parents=True, exist_ok=True)

    base_mat = (
        _l2_normalize_rows(baseline_embeddings)
        if baseline_embeddings.size > 0
        else np.empty((0, 0), dtype=np.float32)
    )
    n_base = int(base_mat.shape[0])
    emb_dim = int(base_mat.shape[1]) if base_mat.ndim == 2 and n_base > 0 else 0

    dedup_mat: np.ndarray | None = None
    n_dedup = 0
    if emb_dim > 0:
        dedup_mat = np.empty((n_base + max(1, worker_target), emb_dim), dtype=np.float32)
        dedup_mat[:n_base] = base_mat
        n_dedup = n_base

    accepted_paths: list[str] = []
    accepted_embs: list[np.ndarray] = []
    accepted_meta: list[dict[str, Any]] = []

    attempts = 0
    rejected_load_or_cbor = 0
    rejected_quality = 0
    rejected_duplicate = 0
    failed_export = 0

    n_seeds = len(seed_paths)
    probs_arr: np.ndarray | None = None
    if seed_weights is not None and len(seed_weights) == n_seeds and n_seeds > 0:
        w = np.asarray(seed_weights, dtype=np.float64)
        w_sum = float(np.sum(w))
        if w_sum > 0.0:
            probs_arr = w / w_sum
    t0 = time.perf_counter()

    with tempfile.TemporaryDirectory(prefix=f"s2s_hyb_w{worker_id:02d}_") as tmp_dir_str:
        scratch_path = Path(tmp_dir_str) / "candidate.SerumPreset"

        while len(accepted_paths) < worker_target and attempts < max_attempts:
            attempts += 1
            recipe = str(rng.choice(RECIPE_NAMES, p=RECIPE_WEIGHTS))
            if n_seeds < 2 and recipe in _CBOR_SWAP_RECIPES:
                recipe = "macro_knob_variant"

            seq_num = start_seq + len(accepted_paths)
            tag = _RECIPE_TAGS[recipe]
            preset_name = f"{HYBRID_PREFIX}W{worker_id:02d}_{seq_num:05d}_{tag}"

            idx_a = (
                int(rng.choice(n_seeds, p=probs_arr))
                if probs_arr is not None
                else int(rng.integers(0, n_seeds))
            )
            path_a = seed_paths[idx_a]
            donor_paths: list[str] = []
            did_nudge = False
            fallback_bytes: bytes

            if recipe == "macro_knob_variant":
                try:
                    fallback_bytes = bytes_cache.get(path_a)
                    loader = getattr(host, "load_preset_bytes", None)
                    if callable(loader):
                        loaded_ok = bool(loader(fallback_bytes))
                    else:
                        loaded_ok = bool(host.load_preset(Path(path_a)))
                except Exception:
                    loaded_ok = False
                    fallback_bytes = b""
                if not loaded_ok:
                    rejected_load_or_cbor += 1
                    continue

                _perturb_host_knobs(host, config, rng, mode="variant")
                description = f"recipe=macro_knob_variant; base={Path(path_a).stem}"
            else:
                # Choose distinct donor parent(s)
                idx_b = int(rng.integers(0, n_seeds - 1))
                if idx_b >= idx_a:
                    idx_b += 1
                path_b = seed_paths[idx_b]

                if recipe == "dual_swap":
                    if n_seeds >= 3:
                        rem_idx = int(rng.integers(0, n_seeds - 2))
                        low, high = (idx_a, idx_b) if idx_a < idx_b else (idx_b, idx_a)
                        idx_c = rem_idx
                        if idx_c >= low:
                            idx_c += 1
                        if idx_c >= high:
                            idx_c += 1
                    else:
                        idx_c = idx_b
                    path_c = seed_paths[idx_c]
                    donor_paths = [path_b, path_c]
                else:
                    path_c = ""
                    donor_paths = [path_b]

                donor_stems = ",".join(Path(p).stem for p in donor_paths)
                description = (
                    f"recipe={recipe}; base={Path(path_a).stem}; donors={donor_stems}"
                )

                try:
                    bytes_a = bytes_cache.get(path_a)
                    bytes_b = bytes_cache.get(path_b)
                    if recipe == "fx_swap":
                        cand_bytes = crossover_serumpresets(
                            bytes_a,
                            bytes_b,
                            ["fx"],
                            preset_name=preset_name,
                            author=HYBRID_AUTHOR,
                            description=description,
                        )
                    elif recipe == "filter_swap":
                        cand_bytes = crossover_serumpresets(
                            bytes_a,
                            bytes_b,
                            ["filters"],
                            preset_name=preset_name,
                            author=HYBRID_AUTHOR,
                            description=description,
                        )
                    elif recipe == "osc_swap":
                        cand_bytes = crossover_serumpresets(
                            bytes_a,
                            bytes_b,
                            ["oscillators"],
                            preset_name=preset_name,
                            author=HYBRID_AUTHOR,
                            description=description,
                        )
                    else:  # dual_swap
                        bytes_c = bytes_cache.get(path_c)
                        inter_bytes = crossover_serumpresets(
                            bytes_a,
                            bytes_b,
                            ["filters"],
                            preset_name=preset_name,
                            author=HYBRID_AUTHOR,
                            description=description,
                        )
                        cand_bytes = crossover_serumpresets(
                            inter_bytes,
                            bytes_c,
                            ["fx"],
                            preset_name=preset_name,
                            author=HYBRID_AUTHOR,
                            description=description,
                        )
                except Exception:
                    rejected_load_or_cbor += 1
                    continue

                if not _load_preset_bytes_into_host(host, cand_bytes, scratch_path):
                    rejected_load_or_cbor += 1
                    continue

                fallback_bytes = cand_bytes
                if float(rng.random()) < _CBOR_NUDGE_PROB:
                    _perturb_host_knobs(
                        host, config, rng, mode="nudge", nudge_sigma=_CBOR_NUDGE_SIGMA
                    )
                    did_nudge = True
                    description = f"{description}; nudge=1"

            try:
                mono = _render_raw_note(host, contract)
            except Exception:
                rejected_quality += 1
                continue

            ok, quality = evaluate_bass_audio_quality(
                mono,
                sample_rate=contract.sample_rate,
                min_rms=min_rms,
                min_low_energy_ratio=hybrid_min_low_ratio,
                min_active_sec=_HYBRID_MIN_ACTIVE_SEC,
            )
            if not ok:
                rejected_quality += 1
                continue

            norm_audio, _ = peak_normalize(mono, target_peak=0.99)
            emb = ac_embedder.encode([norm_audio], sample_rate=contract.sample_rate)[0]
            emb = np.asarray(emb, dtype=np.float32)
            emb_norm = float(np.linalg.norm(emb))
            if emb_norm < 1e-8 or not np.all(np.isfinite(emb)):
                rejected_quality += 1
                continue
            emb = emb / emb_norm

            if dedup_mat is None:
                emb_dim = int(emb.shape[0])
                dedup_mat = np.empty((max(1, worker_target), emb_dim), dtype=np.float32)

            if n_dedup > 0:
                sims = dedup_mat[:n_dedup] @ emb
                max_sim = float(np.max(sims))
            else:
                max_sim = -1.0

            if max_sim >= dedup_threshold:
                rejected_duplicate += 1
                continue

            exported = _export_hybrid_bytes(
                host=host,
                fallback_bytes=fallback_bytes,
                preset_name=preset_name,
                author=HYBRID_AUTHOR,
                description=description,
                sample_rate=contract.sample_rate,
            )
            if not exported:
                failed_export += 1
                continue

            out_path = (output_dir / f"{preset_name}.SerumPreset").resolve()
            try:
                out_path.write_bytes(exported)
            except OSError:
                failed_export += 1
                continue

            dedup_mat[n_dedup] = emb
            n_dedup += 1

            accepted_paths.append(str(out_path))
            accepted_embs.append(emb)
            accepted_meta.append(
                {
                    "recipe": recipe,
                    "base_parent": _resolve_str(path_a),
                    "donor_parents": [_resolve_str(p) for p in donor_paths],
                    "max_sim_to_existing": round(max_sim, 6),
                    "quality": quality,
                    "knob_nudge": bool(did_nudge),
                }
            )

            if checkpoint_dir is not None and len(accepted_paths) % _CHECKPOINT_EVERY == 0:
                _save_worker_checkpoint(
                    ckpt_dir=checkpoint_dir,
                    worker_id=worker_id,
                    accepted_paths=accepted_paths,
                    accepted_embs=accepted_embs,
                    accepted_meta=accepted_meta,
                    attempts=attempts,
                    rejected_load_or_cbor=rejected_load_or_cbor,
                    rejected_quality=rejected_quality,
                    rejected_duplicate=rejected_duplicate,
                    failed_export=failed_export,
                    elapsed_sec=time.perf_counter() - t0,
                    emb_dim=emb_dim,
                )

            if verbose and len(accepted_paths) % 25 == 0:
                elapsed = time.perf_counter() - t0
                acc_rate = 100.0 * len(accepted_paths) / max(attempts, 1)
                rate = len(accepted_paths) / max(elapsed, 1e-6)
                print(
                    f"  [Stage B | Worker {worker_id:02d}] {len(accepted_paths)}/{worker_target} "
                    f"hybrids ({attempts} attempts, {acc_rate:.1f}% acc, {rate:.1f}/s)",
                    flush=True,
                )

    elapsed_total = time.perf_counter() - t0
    if checkpoint_dir is not None:
        _save_worker_checkpoint(
            ckpt_dir=checkpoint_dir,
            worker_id=worker_id,
            accepted_paths=accepted_paths,
            accepted_embs=accepted_embs,
            accepted_meta=accepted_meta,
            attempts=attempts,
            rejected_load_or_cbor=rejected_load_or_cbor,
            rejected_quality=rejected_quality,
            rejected_duplicate=rejected_duplicate,
            failed_export=failed_export,
            elapsed_sec=elapsed_total,
            emb_dim=emb_dim,
        )

    emb_arr = (
        np.stack(accepted_embs, axis=0).astype(np.float32)
        if accepted_embs
        else np.empty((0, emb_dim), dtype=np.float32)
    )
    return {
        "worker_id": worker_id,
        "accepted_paths": accepted_paths,
        "accepted_embeddings": emb_arr,
        "accepted_metadata": accepted_meta,
        "attempts": attempts,
        "rejected_load_or_cbor": rejected_load_or_cbor,
        "rejected_quality": rejected_quality,
        "rejected_duplicate": rejected_duplicate,
        "failed_export": failed_export,
        "elapsed_sec": elapsed_total,
    }


def _hybridize_worker(payload: dict[str, Any]) -> dict[str, Any]:
    """Top-level Windows spawn-safe Stage B worker."""
    torch.set_num_threads(1)
    worker_id = int(payload["worker_id"])
    stagger = float(payload.get("startup_delay", worker_id * 0.4))
    if stagger > 0.0:
        time.sleep(stagger)

    config: SynthConfig = payload["config"]
    host = SerumHost(
        vst_path=Path(payload["vst_path"]),
        sample_rate=config.audio_contract.sample_rate,
        backend=payload["backend"],
        plugin_name=payload["plugin_name"],
    )
    ckpt_raw = payload.get("checkpoint_dir")
    return _generate_hybrids_on_host(
        host=host,
        config=config,
        seed_paths=payload["seed_paths"],
        baseline_embeddings=payload["baseline_embeddings"],
        output_dir=Path(payload["output_dir"]),
        worker_id=worker_id,
        worker_target=int(payload["worker_target"]),
        max_attempts=int(payload["max_attempts"]),
        start_seq=int(payload["start_seq"]),
        min_rms=float(payload["min_rms"]),
        hybrid_min_low_ratio=float(payload["hybrid_min_low_ratio"]),
        dedup_threshold=float(payload["dedup_threshold"]),
        worker_seed=int(payload["worker_seed"]),
        verbose=True,
        seed_weights=payload.get("seed_weights"),
        checkpoint_dir=Path(ckpt_raw) if ckpt_raw else None,
    )


def _hybridize_worker_proc(payload: dict[str, Any]) -> None:
    """Isolated `multiprocessing.Process` target for crash-resilient Stage B execution."""
    _hybridize_worker(payload)


def _run_resilient_stage_b_workers(
    n_w: int,
    base_share: int,
    rem: int,
    cfg: SynthConfig,
    seed_paths: list[str],
    seed_weights: list[float] | None,
    baseline_embs: np.ndarray,
    out_dir_resolved: Path,
    start_seq: int,
    min_rms: float,
    hybrid_min_low_ratio: float,
    dedup_threshold: float,
    seed: int,
    resolved_vst: Path,
    resolved_plugin_name: str | None,
    backend: SynthBackend,
) -> list[dict[str, Any]]:
    """Run Stage B across isolated `Process` workers; salvage & respawn if a VST3 worker crashes."""
    ctx = multiprocessing.get_context("spawn")
    emb_dim = int(baseline_embs.shape[1]) if baseline_embs.ndim == 2 else 0
    seed_gen = np.random.SeedSequence(int(seed))

    slot_state: dict[int, dict[str, Any]] = {}
    for w_idx in range(n_w):
        w_target = base_share + (1 if w_idx < rem else 0)
        slot_state[w_idx] = {
            "worker_id": w_idx,
            "target": w_target,
            "respawns": 0,
            "next_seq": start_seq,
            "accepted_paths": [],
            "accepted_embs": [],
            "accepted_meta": [],
            "attempts": 0,
            "rejected_load_or_cbor": 0,
            "rejected_quality": 0,
            "rejected_duplicate": 0,
            "failed_export": 0,
            "elapsed_sec": 0.0,
            "proc": None,
            "ckpt_dir": None,
            "done": False,
        }

    def _spawn_slot(w_idx: int, root_ckpt: Path, initial_delay: float) -> None:
        st = slot_state[w_idx]
        remaining = st["target"] - len(st["accepted_paths"])
        if remaining <= 0:
            st["done"] = True
            return
        ckpt_dir = root_ckpt / f"w{w_idx:02d}_r{st['respawns']:02d}"
        ckpt_dir.mkdir(parents=True, exist_ok=True)

        if st["accepted_embs"]:
            slot_baseline = _l2_normalize_rows(
                np.concatenate([baseline_embs, np.stack(st["accepted_embs"], axis=0)], axis=0)
            )
        else:
            slot_baseline = baseline_embs

        child_seed = int(seed_gen.spawn(1)[0].generate_state(1, dtype=np.uint64)[0])
        payload = {
            "worker_id": w_idx,
            "startup_delay": initial_delay,
            "config": cfg,
            "seed_paths": list(seed_paths),
            "seed_weights": list(seed_weights) if seed_weights is not None else None,
            "baseline_embeddings": slot_baseline,
            "output_dir": str(out_dir_resolved),
            "checkpoint_dir": str(ckpt_dir),
            "worker_target": remaining,
            "max_attempts": max(remaining * 6, remaining + 200),
            "start_seq": int(st["next_seq"]),
            "min_rms": float(min_rms),
            "hybrid_min_low_ratio": float(hybrid_min_low_ratio),
            "dedup_threshold": float(dedup_threshold),
            "worker_seed": child_seed,
            "vst_path": str(resolved_vst),
            "plugin_name": resolved_plugin_name,
            "backend": backend,
        }
        proc = ctx.Process(target=_hybridize_worker_proc, args=(payload,))
        proc.start()
        st["proc"] = proc
        st["ckpt_dir"] = ckpt_dir

    with tempfile.TemporaryDirectory(prefix="s2s_stageb_ckpt_") as ckpt_root_str:
        ckpt_root = Path(ckpt_root_str)
        for w_idx in range(n_w):
            _spawn_slot(w_idx, ckpt_root, initial_delay=w_idx * 0.4)

        while any(not st["done"] for st in slot_state.values()):
            for w_idx in range(n_w):
                st = slot_state[w_idx]
                if st["done"]:
                    continue
                proc = st["proc"]
                if proc is None:
                    st["done"] = True
                    continue
                if proc.is_alive():
                    continue

                proc.join()
                exitcode = proc.exitcode
                ckpt = _load_worker_checkpoint(st["ckpt_dir"], emb_dim)
                salvaged_n = 0
                if ckpt is not None:
                    new_paths = ckpt["accepted_paths"]
                    new_embs = ckpt["accepted_embeddings"]
                    new_metas = ckpt["accepted_metadata"]
                    salvaged_n = len(new_paths)
                    st["accepted_paths"].extend(new_paths)
                    if salvaged_n > 0:
                        st["accepted_embs"].extend(new_embs[i] for i in range(salvaged_n))
                    st["accepted_meta"].extend(new_metas)
                    st["attempts"] += int(ckpt.get("attempts", 0))
                    st["rejected_load_or_cbor"] += int(ckpt.get("rejected_load_or_cbor", 0))
                    st["rejected_quality"] += int(ckpt.get("rejected_quality", 0))
                    st["rejected_duplicate"] += int(ckpt.get("rejected_duplicate", 0))
                    st["failed_export"] += int(ckpt.get("failed_export", 0))
                    st["elapsed_sec"] += float(ckpt.get("elapsed_sec", 0.0))

                # Clean up any uncheckpointed orphan files from this slot and advance start_seq
                w_prefix = f"{HYBRID_PREFIX}W{w_idx:02d}_"
                tracked_keys = {_path_key(p) for p in st["accepted_paths"]}
                kept_w: list[Path] = []
                for fpath in out_dir_resolved.glob(f"{w_prefix}*.SerumPreset"):
                    if not fpath.is_file():
                        continue
                    if _path_key(fpath) not in tracked_keys:
                        fpath.unlink(missing_ok=True)
                    else:
                        kept_w.append(fpath)
                st["next_seq"] = max(st["next_seq"] + salvaged_n, _next_hybrid_seq(kept_w))

                if exitcode == 0:
                    st["done"] = True
                    print(
                        f"  [Stage B] Worker {w_idx:02d} finished: "
                        f"{len(st['accepted_paths'])} accepted / {st['attempts']} attempts "
                        f"in {st['elapsed_sec']:.1f}s",
                        flush=True,
                    )
                else:
                    remaining = st["target"] - len(st["accepted_paths"])
                    if remaining > 0 and st["respawns"] < _MAX_WORKER_RESPAWNS:
                        st["respawns"] += 1
                        print(
                            f"  [Stage B] Worker {w_idx:02d} crashed (exitcode={exitcode}); "
                            f"salvaged {salvaged_n} hybrids. Respawning ({st['respawns']}/{_MAX_WORKER_RESPAWNS}) "
                            f"for remaining {remaining}...",
                            flush=True,
                        )
                        _spawn_slot(w_idx, ckpt_root, initial_delay=0.5)
                    else:
                        st["done"] = True
                        print(
                            f"  [Stage B] Worker {w_idx:02d} stopped after crash (exitcode={exitcode}); "
                            f"kept {len(st['accepted_paths'])} salvaged hybrids.",
                            flush=True,
                        )
            time.sleep(0.25)

    results: list[dict[str, Any]] = []
    for w_idx in range(n_w):
        st = slot_state[w_idx]
        emb_arr = (
            np.stack(st["accepted_embs"], axis=0).astype(np.float32)
            if st["accepted_embs"]
            else np.empty((0, emb_dim), dtype=np.float32)
        )
        results.append(
            {
                "worker_id": w_idx,
                "accepted_paths": st["accepted_paths"],
                "accepted_embeddings": emb_arr,
                "accepted_metadata": st["accepted_meta"],
                "attempts": st["attempts"],
                "rejected_load_or_cbor": st["rejected_load_or_cbor"],
                "rejected_quality": st["rejected_quality"],
                "rejected_duplicate": st["rejected_duplicate"],
                "failed_export": st["failed_export"],
                "elapsed_sec": st["elapsed_sec"],
            }
        )
    return results


def _compute_mean_nn_similarity(embeddings: np.ndarray, chunk_size: int = 1024) -> float:
    """Compute mean nearest-neighbor cosine similarity across rows without O(N^2) RAM."""
    n = int(embeddings.shape[0])
    if n < 2:
        return 0.0
    mat = _l2_normalize_rows(embeddings)
    nn_sims = np.empty(n, dtype=np.float32)
    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        block = mat[start:end] @ mat.T
        row_idx = np.arange(end - start)
        col_idx = np.arange(start, end)
        block[row_idx, col_idx] = -np.inf
        nn_sims[start:end] = np.max(block, axis=1)
    return float(np.mean(nn_sims))


def _sort_path_emb_pairs(
    paths: list[str],
    embs: np.ndarray,
) -> tuple[list[str], np.ndarray]:
    if not paths:
        return [], np.empty((0, 0), dtype=np.float32)
    order = sorted(range(len(paths)), key=lambda i: paths[i].lower())
    sorted_paths = [paths[i] for i in order]
    sorted_embs = embs[order].astype(np.float32, copy=False)
    return sorted_paths, sorted_embs


def expand_preset_library(
    config_path: Path | str | None = None,
    presets_dir: Path | str | None = None,
    extra_presets_dirs: Sequence[Path | str] | None = None,
    output_dir: Path | str = Path("data/expanded_presets"),
    target_hybrids: int = 1500,
    target_total: int | None = None,
    include_bass_capable_synths: bool = True,
    synth_min_low_ratio: float = 0.15,
    hybrid_min_low_ratio: float = 0.08,
    dedup_threshold: float = 0.975,
    min_rms: float = 1e-3,
    max_hybrid_seed_kb: int = 4096,
    workers: int = 1,
    seed: int = 42,
    append: bool = False,
    save_acoustic_index: Path | str | None = None,
    vst_path: Path | str | None = None,
    plugin_name: str | None = None,
    backend: SynthBackend = "pedalboard",
    host: SerumHost | None = None,
    config: SynthConfig | None = None,
) -> PresetExpansionResult:
    """Run the full 3-stage Serum 2 preset library expansion pipeline."""
    t_total_start = time.perf_counter()
    env = EnvSettings.from_env()
    cfg = config or SynthConfig.from_json(config_path or DEFAULT_CONFIG_PATH)

    resolved_presets_dir = Path(presets_dir) if presets_dir is not None else env.presets_dir
    extra_dirs = [Path(d) for d in (extra_presets_dirs or []) if d is not None]
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_dir_resolved = out_dir.resolve()

    resolved_vst = Path(vst_path) if vst_path is not None else env.serum_vst_path
    resolved_plugin_name = plugin_name if plugin_name is not None else env.serum_plugin_name
    num_workers_req = max(1, int(workers))

    # Clean up stale HYB_*.SerumPreset files unless append=True
    existing_hybrid_files: list[Path] = []
    previous_hybrid_metadata: dict[str, dict[str, Any]] = {}
    if append:
        existing_hybrid_files = _list_existing_hybrids(out_dir)
        prev_catalog_path = out_dir / "catalog.json"
        if prev_catalog_path.exists():
            try:
                prev_raw = json.loads(prev_catalog_path.read_text(encoding="utf-8"))
                raw_meta = prev_raw.get("hybrid_metadata", {})
                if isinstance(raw_meta, dict):
                    previous_hybrid_metadata = {
                        _resolve_str(k): v for k, v in raw_meta.items() if isinstance(v, dict)
                    }
            except Exception:
                previous_hybrid_metadata = {}
    else:
        stale_files = _list_existing_hybrids(out_dir)
        for stale in stale_files:
            try:
                stale.unlink(missing_ok=True)
            except OSError:
                pass
        if stale_files:
            print(f"Cleaned {len(stale_files)} stale hybrid presets in '{out_dir}'.")

    # ------------------------------------------------------------------
    # Stage A: Real Seed Discovery & Screening
    # ------------------------------------------------------------------
    t_stage_a = time.perf_counter()
    search_dirs: list[Path] = [resolved_presets_dir, *extra_dirs]

    def _is_excluded_output_hybrid(p: Path) -> bool:
        if _is_inside_dir(p, out_dir_resolved):
            if out_dir_resolved != resolved_presets_dir.resolve():
                return True
            return p.name.upper().startswith(HYBRID_PREFIX)
        return False

    explicit_bass_candidates = [
        p
        for p in discover_presets(
            search_dirs,
            keywords=cfg.preset_filter_keywords,
            exclude_keywords=cfg.preset_exclude_keywords,
            extensions=[".serumpreset"],
        )
        if not _is_excluded_output_hybrid(p)
    ]
    explicit_keys = {_path_key(p) for p in explicit_bass_candidates}

    max_seed_bytes = max(0, int(max_hybrid_seed_kb)) * 1024
    other_synth_candidates: list[Path] = []
    if include_bass_capable_synths:
        synth_excludes = tuple(
            dict.fromkeys(
                list(cfg.preset_exclude_keywords) + list(_NON_BASS_SYNTH_EXCLUDE_KEYWORDS)
            )
        )
        all_non_excluded = discover_presets(
            search_dirs,
            keywords=None,
            exclude_keywords=synth_excludes,
            extensions=[".serumpreset"],
        )
        other_synth_candidates = [
            p
            for p in all_non_excluded
            if _path_key(p) not in explicit_keys
            and not _is_excluded_output_hybrid(p)
            and _is_crossover_safe_preset(p, max_bytes=max_seed_bytes)
        ]

    stage_a_items: list[tuple[str, str]] = [
        (_resolve_str(p), "explicit_bass") for p in explicit_bass_candidates
    ]
    stage_a_items.extend((_resolve_str(p), "other_synth") for p in other_synth_candidates)
    stage_a_items.extend((_resolve_str(p), "existing_hybrid") for p in existing_hybrid_files)

    if not explicit_bass_candidates and not other_synth_candidates:
        raise FileNotFoundError(
            f"No native .SerumPreset candidates discovered in {[str(d) for d in search_dirs]}."
        )

    print(
        f"[Stage A] Screening {len(explicit_bass_candidates)} explicit bass + "
        f"{len(other_synth_candidates)} synth candidates"
        + (f" + {len(existing_hybrid_files)} existing hybrids" if existing_hybrid_files else "")
        + "..."
    )

    local_host: Any | None = host
    stage_a_results: list[dict[str, Any]] = []
    if num_workers_req > 1 and host is None and len(stage_a_items) >= 2:
        n_w = min(num_workers_req, len(stage_a_items))
        ctx = multiprocessing.get_context("spawn")
        contract_dict = _contract_to_dict(cfg.audio_contract)
        with ProcessPoolExecutor(max_workers=n_w, mp_context=ctx) as pool:
            futures = []
            for w_idx in range(n_w):
                payload = {
                    "worker_id": w_idx,
                    "items": stage_a_items[w_idx::n_w],
                    "audio_contract": contract_dict,
                    "vst_path": str(resolved_vst),
                    "plugin_name": resolved_plugin_name,
                    "backend": backend,
                    "min_rms": float(min_rms),
                    "synth_min_low_ratio": float(synth_min_low_ratio),
                }
                futures.append(pool.submit(_screen_seeds_worker, payload))
            for fut in as_completed(futures):
                stage_a_results.append(fut.result())
        stage_a_results.sort(key=lambda r: int(r["worker_id"]))
    else:
        if local_host is None:
            local_host = SerumHost(
                vst_path=resolved_vst,
                sample_rate=cfg.audio_contract.sample_rate,
                backend=backend,
                plugin_name=resolved_plugin_name,
            )
        stage_a_results.append(
            _screen_seed_items(
                host=local_host,
                items=stage_a_items,
                contract=cfg.audio_contract,
                min_rms=float(min_rms),
                synth_min_low_ratio=float(synth_min_low_ratio),
                worker_id=0,
                verbose=True,
            )
        )

    real_bass_paths_raw: list[str] = []
    real_bass_emb_chunks: list[np.ndarray] = []
    synth_paths_raw: list[str] = []
    synth_emb_chunks: list[np.ndarray] = []
    existing_hyb_paths_raw: list[str] = []
    existing_hyb_emb_chunks: list[np.ndarray] = []

    stage_a_skipped_load = 0
    stage_a_skipped_invalid = 0
    stage_a_skipped_silent = 0
    stage_a_rejected_non_bass_synth = 0

    for res in stage_a_results:
        stage_a_skipped_load += int(res["skipped_load"])
        stage_a_skipped_invalid += int(res["skipped_invalid"])
        stage_a_skipped_silent += int(res["skipped_silent"])
        stage_a_rejected_non_bass_synth += int(res["rejected_non_bass_synth"])
        if res["real_bass_paths"]:
            real_bass_paths_raw.extend(res["real_bass_paths"])
            real_bass_emb_chunks.append(res["real_bass_embeddings"])
        if res["synth_paths"]:
            synth_paths_raw.extend(res["synth_paths"])
            synth_emb_chunks.append(res["synth_embeddings"])
        if res["existing_hyb_paths"]:
            existing_hyb_paths_raw.extend(res["existing_hyb_paths"])
            existing_hyb_emb_chunks.append(res["existing_hyb_embeddings"])

    real_bass_presets, real_bass_embs = _sort_path_emb_pairs(
        real_bass_paths_raw,
        np.concatenate(real_bass_emb_chunks, axis=0)
        if real_bass_emb_chunks
        else np.empty((0, 0), dtype=np.float32),
    )
    bass_capable_synth_presets, synth_embs = _sort_path_emb_pairs(
        synth_paths_raw,
        np.concatenate(synth_emb_chunks, axis=0)
        if synth_emb_chunks
        else np.empty((0, 0), dtype=np.float32),
    )
    existing_hyb_presets, existing_hyb_embs = _sort_path_emb_pairs(
        existing_hyb_paths_raw,
        np.concatenate(existing_hyb_emb_chunks, axis=0)
        if existing_hyb_emb_chunks
        else np.empty((0, 0), dtype=np.float32),
    )

    real_seed_presets = real_bass_presets + bass_capable_synth_presets
    if not real_seed_presets:
        raise RuntimeError(
            "Stage A screening produced 0 valid real bass/synth seeds "
            f"(explicit_bass={len(explicit_bass_candidates)}, "
            f"other_synths={len(other_synth_candidates)}, "
            f"skipped_load={stage_a_skipped_load}, "
            f"skipped_silent={stage_a_skipped_silent}, "
            f"skipped_invalid={stage_a_skipped_invalid}, "
            f"rejected_non_bass_synth={stage_a_rejected_non_bass_synth})."
        )

    seed_emb_parts = [arr for arr in (real_bass_embs, synth_embs) if arr.size > 0]
    real_seed_embs = _l2_normalize_rows(np.concatenate(seed_emb_parts, axis=0))

    baseline_parts = [real_seed_embs]
    if existing_hyb_embs.size > 0:
        baseline_parts.append(_l2_normalize_rows(existing_hyb_embs))
    baseline_embs = _l2_normalize_rows(np.concatenate(baseline_parts, axis=0))

    stage_a_elapsed = time.perf_counter() - t_stage_a
    print(
        f"[Stage A] Verified {len(real_bass_presets)} real bass + "
        f"{len(bass_capable_synth_presets)} bass-capable synth seeds "
        f"({len(real_seed_presets)} total) in {stage_a_elapsed:.1f}s."
    )

    # Compute effective target hybrids
    if target_total is not None:
        effective_target_hybrids = max(
            0, int(target_total) - len(real_seed_presets) - len(existing_hyb_presets)
        )
    else:
        effective_target_hybrids = max(0, int(target_hybrids))

    # ------------------------------------------------------------------
    # Stage B: Native CBOR Module Hybridization & Diversification
    # ------------------------------------------------------------------
    t_stage_b = time.perf_counter()
    stage_b_results: list[dict[str, Any]] = []
    start_seq = _next_hybrid_seq(existing_hybrid_files) if append else 1

    # Filter Stage B parent pool to crossover-safe Wavetable presets (<= max_hybrid_seed_kb,
    # no Multisample/Granular/Spectral/Sample/Clip tags) and weight real bass parents at 85%.
    safe_real_bass = [
        p for p in real_bass_presets if _is_crossover_safe_preset(p, max_bytes=max_seed_bytes)
    ]
    safe_synths = [
        p
        for p in bass_capable_synth_presets
        if _is_crossover_safe_preset(p, max_bytes=max_seed_bytes)
    ]
    hybrid_seed_pool = safe_real_bass + safe_synths
    if not hybrid_seed_pool:
        hybrid_seed_pool = list(real_seed_presets)
        hybrid_seed_weights: list[float] | None = None
    elif safe_real_bass and safe_synths:
        w_bass = _REAL_BASS_PARENT_WEIGHT / len(safe_real_bass)
        w_synth = (1.0 - _REAL_BASS_PARENT_WEIGHT) / len(safe_synths)
        hybrid_seed_weights = [w_bass] * len(safe_real_bass) + [w_synth] * len(safe_synths)
    else:
        hybrid_seed_weights = None

    skipped_unsafe_parents = len(real_seed_presets) - len(hybrid_seed_pool)
    if skipped_unsafe_parents > 0:
        print(
            f"[Stage B] Crossover parent pool: {len(hybrid_seed_pool)} safe presets "
            f"({len(safe_real_bass)} bass + {len(safe_synths)} synth; kept "
            f"{skipped_unsafe_parents} oversized/multisample/granular seeds out of CBOR swaps)."
        )

    if effective_target_hybrids > 0:
        use_parallel_b = num_workers_req > 1 and host is None and effective_target_hybrids >= 2
        if use_parallel_b:
            n_w = min(num_workers_req, effective_target_hybrids)
            overshoot_total = int(math.ceil(effective_target_hybrids * 1.15))
            base_share, rem = divmod(overshoot_total, n_w)

            print(
                f"[Stage B] Generating {effective_target_hybrids} target hybrids "
                f"(worker overshoot={overshoot_total}) across {n_w} isolated resilient workers..."
            )
            stage_b_results = _run_resilient_stage_b_workers(
                n_w=n_w,
                base_share=base_share,
                rem=rem,
                cfg=cfg,
                seed_paths=hybrid_seed_pool,
                seed_weights=hybrid_seed_weights,
                baseline_embs=baseline_embs,
                out_dir_resolved=out_dir_resolved,
                start_seq=start_seq,
                min_rms=float(min_rms),
                hybrid_min_low_ratio=float(hybrid_min_low_ratio),
                dedup_threshold=float(dedup_threshold),
                seed=int(seed),
                resolved_vst=resolved_vst,
                resolved_plugin_name=resolved_plugin_name,
                backend=backend,
            )
        else:
            if local_host is None:
                local_host = SerumHost(
                    vst_path=resolved_vst,
                    sample_rate=cfg.audio_contract.sample_rate,
                    backend=backend,
                    plugin_name=resolved_plugin_name,
                )
            w_target = effective_target_hybrids
            w_max_attempts = max(w_target * 6, w_target + 200)
            print(
                f"[Stage B] Generating {effective_target_hybrids} target hybrids "
                f"(single-process, max_attempts={w_max_attempts})..."
            )
            stage_b_results.append(
                _generate_hybrids_on_host(
                    host=local_host,
                    config=cfg,
                    seed_paths=hybrid_seed_pool,
                    baseline_embeddings=baseline_embs,
                    output_dir=out_dir_resolved,
                    worker_id=0,
                    worker_target=w_target,
                    max_attempts=w_max_attempts,
                    start_seq=start_seq,
                    min_rms=float(min_rms),
                    hybrid_min_low_ratio=float(hybrid_min_low_ratio),
                    dedup_threshold=float(dedup_threshold),
                    worker_seed=int(seed),
                    verbose=True,
                    seed_weights=hybrid_seed_weights,
                )
            )
    stage_b_elapsed = time.perf_counter() - t_stage_b

    # ------------------------------------------------------------------
    # Stage C: Global Cross-Worker Acoustic Deduplication & Catalog
    # ------------------------------------------------------------------
    total_attempts = 0
    worker_accepted_total = 0
    rejected_load_or_cbor = 0
    rejected_quality = 0
    rejected_duplicate = 0
    failed_export = 0

    worker_queues: list[list[tuple[str, np.ndarray, dict[str, Any]]]] = []
    for res in stage_b_results:
        total_attempts += int(res["attempts"])
        rejected_load_or_cbor += int(res["rejected_load_or_cbor"])
        rejected_quality += int(res["rejected_quality"])
        rejected_duplicate += int(res["rejected_duplicate"])
        failed_export += int(res["failed_export"])
        paths_w = res["accepted_paths"]
        embs_w = res["accepted_embeddings"]
        metas_w = res["accepted_metadata"]
        worker_accepted_total += len(paths_w)
        worker_queues.append(
            [(paths_w[i], embs_w[i], metas_w[i]) for i in range(len(paths_w))]
        )

    # Interleave worker candidates round-robin so trimming preserves balanced diversity
    interleaved: list[tuple[str, np.ndarray, dict[str, Any]]] = []
    max_q = max((len(q) for q in worker_queues), default=0)
    for row_idx in range(max_q):
        for q in worker_queues:
            if row_idx < len(q):
                interleaved.append(q[row_idx])

    emb_dim = int(baseline_embs.shape[1])
    kept_capacity = int(baseline_embs.shape[0]) + effective_target_hybrids
    kept_mat = np.empty((max(1, kept_capacity), emb_dim), dtype=np.float32)
    n_kept = int(baseline_embs.shape[0])
    kept_mat[:n_kept] = baseline_embs

    new_hybrid_presets: list[str] = []
    new_hybrid_embs: list[np.ndarray] = []
    new_hybrid_metadata: dict[str, dict[str, Any]] = {}
    dedup_cross_worker = 0
    trimmed_excess = 0

    for path_str, emb, meta in interleaved:
        resolved = _resolve_str(path_str)
        if len(new_hybrid_presets) >= effective_target_hybrids:
            Path(resolved).unlink(missing_ok=True)
            trimmed_excess += 1
            continue

        emb_vec = np.asarray(emb, dtype=np.float32)
        emb_vec = emb_vec / max(float(np.linalg.norm(emb_vec)), 1e-8)
        max_sim = float(np.max(kept_mat[:n_kept] @ emb_vec)) if n_kept > 0 else -1.0

        if max_sim >= dedup_threshold:
            Path(resolved).unlink(missing_ok=True)
            dedup_cross_worker += 1
            continue

        updated_meta = dict(meta)
        updated_meta["max_sim_to_existing"] = round(max_sim, 6)
        kept_mat[n_kept] = emb_vec
        n_kept += 1
        new_hybrid_presets.append(resolved)
        new_hybrid_embs.append(emb_vec)
        new_hybrid_metadata[resolved] = updated_meta

    # Combine existing hybrids (when append=True) + newly accepted hybrids
    hybrid_presets: list[str] = []
    hybrid_metadata: dict[str, dict[str, Any]] = {}
    for p in existing_hyb_presets:
        hybrid_presets.append(p)
        if p in previous_hybrid_metadata:
            hybrid_metadata[p] = previous_hybrid_metadata[p]
        else:
            hybrid_metadata[p] = {
                "recipe": "existing",
                "base_parent": p,
                "donor_parents": [],
                "max_sim_to_existing": None,
                "quality": {},
            }
    for p in new_hybrid_presets:
        hybrid_presets.append(p)
        hybrid_metadata[p] = new_hybrid_metadata[p]

    # Assemble combined ordered unique preset list and aligned embedding matrix
    all_presets: list[str] = []
    all_emb_rows: list[np.ndarray] = []
    seen_all: set[str] = set()

    def _append_group(paths: Sequence[str], embs: np.ndarray | Sequence[np.ndarray]) -> None:
        for i, p in enumerate(paths):
            k = _path_key(p)
            if k in seen_all:
                continue
            seen_all.add(k)
            all_presets.append(p)
            all_emb_rows.append(np.asarray(embs[i], dtype=np.float32))

    _append_group(real_bass_presets, real_bass_embs)
    _append_group(bass_capable_synth_presets, synth_embs)
    if existing_hyb_presets:
        _append_group(existing_hyb_presets, existing_hyb_embs)
    if new_hybrid_presets:
        _append_group(new_hybrid_presets, new_hybrid_embs)

    all_embeddings = _l2_normalize_rows(np.stack(all_emb_rows, axis=0).astype(np.float32))
    mean_nn_sim = _compute_mean_nn_similarity(all_embeddings)

    recipe_counts: dict[str, int] = {r: 0 for r in RECIPE_NAMES}
    for p in new_hybrid_presets:
        rec = str(new_hybrid_metadata[p].get("recipe", "unknown"))
        recipe_counts[rec] = recipe_counts.get(rec, 0) + 1

    acceptance_rate = (
        len(new_hybrid_presets) / float(total_attempts) if total_attempts > 0 else 0.0
    )
    total_elapsed = time.perf_counter() - t_total_start

    stats: dict[str, Any] = {
        "explicit_bass_discovered": len(explicit_bass_candidates),
        "other_synth_discovered": len(other_synth_candidates),
        "real_bass_count": len(real_bass_presets),
        "bass_capable_synth_count": len(bass_capable_synth_presets),
        "real_seed_count": len(real_seed_presets),
        "existing_hybrid_count": len(existing_hyb_presets),
        "new_hybrid_count": len(new_hybrid_presets),
        "hybrid_count": len(hybrid_presets),
        "total_presets": len(all_presets),
        "target_hybrids": effective_target_hybrids,
        "stage_a_skipped_load": stage_a_skipped_load,
        "stage_a_skipped_invalid": stage_a_skipped_invalid,
        "stage_a_skipped_silent": stage_a_skipped_silent,
        "stage_a_rejected_non_bass_synth": stage_a_rejected_non_bass_synth,
        "stage_b_attempts": total_attempts,
        "stage_b_worker_accepted": worker_accepted_total,
        "stage_b_rejected_load_or_cbor": rejected_load_or_cbor,
        "stage_b_rejected_quality": rejected_quality,
        "stage_b_rejected_duplicate": rejected_duplicate,
        "stage_b_failed_export": failed_export,
        "stage_c_dedup_removed": dedup_cross_worker,
        "stage_c_trimmed_excess": trimmed_excess,
        "acceptance_rate": round(acceptance_rate, 4),
        "recipe_counts": recipe_counts,
        "mean_nearest_neighbor_sim": round(mean_nn_sim, 6),
        "dedup_threshold": float(dedup_threshold),
        "synth_min_low_ratio": float(synth_min_low_ratio),
        "hybrid_min_low_ratio": float(hybrid_min_low_ratio),
        "min_rms": float(min_rms),
        "stage_a_elapsed_sec": round(stage_a_elapsed, 2),
        "stage_b_elapsed_sec": round(stage_b_elapsed, 2),
        "elapsed_sec": round(total_elapsed, 2),
    }

    catalog: dict[str, Any] = {
        "schema_version": cfg.schema_version,
        "instrument": cfg.instrument,
        "presets_dir": _resolve_str(resolved_presets_dir),
        "output_dir": str(out_dir_resolved),
        "real_bass_presets": real_bass_presets,
        "bass_capable_synth_presets": bass_capable_synth_presets,
        "hybrid_presets": hybrid_presets,
        "all_presets": all_presets,
        "hybrid_metadata": hybrid_metadata,
        "stats": stats,
    }
    if extra_dirs:
        catalog["extra_presets_dirs"] = [_resolve_str(d) for d in extra_dirs]

    catalog_path = (out_dir_resolved / "catalog.json").resolve()
    catalog_path.write_text(json.dumps(catalog, indent=2), encoding="utf-8")

    acoustic_index_out: Path | None = None
    if save_acoustic_index is not None:
        from src.model.acoustic_encoder import ACOUSTIC_EMBEDDER_VERSION

        unique_count = int(len(np.unique(np.round(all_embeddings, 4), axis=0)))
        index_metadata: dict[str, Any] = {
            "embedder": "acoustic",
            "acoustic_version": ACOUSTIC_EMBEDDER_VERSION,
            "checkpoint": None,
            "presets_dir": _resolve_str(resolved_presets_dir),
            "preset_manifest": str(catalog_path),
            "instrument": cfg.instrument,
            "schema_version": cfg.schema_version,
            "sample_rate": cfg.audio_contract.sample_rate,
            "use_keyword_filter": False,
            "num_discovered": len(all_presets),
            "num_indexed": len(all_presets),
            "unique_embeddings": unique_count,
            "real_bass_count": len(real_bass_presets),
            "bass_capable_synth_count": len(bass_capable_synth_presets),
            "hybrid_count": len(hybrid_presets),
        }
        if extra_dirs:
            index_metadata["extra_presets_dirs"] = [_resolve_str(d) for d in extra_dirs]

        preset_index = PresetIndex(
            preset_paths=all_presets,
            embeddings=all_embeddings,
            metadata=index_metadata,
        )
        acoustic_index_out = preset_index.save(save_acoustic_index)

    print(
        f"[Stage C] Catalog written to '{catalog_path}' | "
        f"total={len(all_presets)} (real_bass={len(real_bass_presets)}, "
        f"synths={len(bass_capable_synth_presets)}, hybrids={len(hybrid_presets)}) | "
        f"mean_nn_sim={mean_nn_sim:.4f} | acc={acceptance_rate * 100.0:.1f}% | "
        f"elapsed={total_elapsed:.1f}s"
    )
    if acoustic_index_out is not None:
        print(
            f"[Stage C] Saved acoustic PresetIndex ({len(all_presets)} presets, "
            f"dim={all_embeddings.shape[1]}) directly to '{acoustic_index_out}'."
        )

    return PresetExpansionResult(
        catalog_path=catalog_path,
        catalog=catalog,
        real_bass_presets=[Path(p) for p in real_bass_presets],
        bass_capable_synth_presets=[Path(p) for p in bass_capable_synth_presets],
        hybrid_presets=[Path(p) for p in hybrid_presets],
        all_presets=[Path(p) for p in all_presets],
        stats=stats,
        acoustic_index_path=acoustic_index_out,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Expand a native Serum 2 .SerumPreset bass library via bass-capable synth "
            "screening, CBOR module hybridization, and acoustic deduplication."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to parameter schema JSON (default: configs/bass_v1.json).",
    )
    parser.add_argument(
        "--presets-dir",
        type=Path,
        default=None,
        help="Root directory to scan recursively for `.SerumPreset` files (defaults to PRESETS_DIR from .env).",
    )
    parser.add_argument(
        "--extra-presets-dir",
        action="append",
        type=Path,
        default=None,
        help="Additional directory to scan recursively for `.SerumPreset` files (may be repeated).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/expanded_presets"),
        help="Output directory for generated `HYB_*.SerumPreset` files and `catalog.json` (default: data/expanded_presets).",
    )
    parser.add_argument(
        "--target-hybrids",
        type=int,
        default=1500,
        help="Target number of acoustically unique hybrid presets to generate (default: 1500).",
    )
    parser.add_argument(
        "--target-total",
        type=int,
        default=None,
        help="Optional total library size target; overrides --target-hybrids with max(0, target_total - len(real_seeds)).",
    )
    parser.add_argument(
        "--no-bass-capable-synths",
        action="store_true",
        help="Disable Stage A screening of non-explicit synth presets for bass capability.",
    )
    parser.add_argument(
        "--synth-min-low-ratio",
        type=float,
        default=0.15,
        help="Minimum 25-400 Hz energy ratio for keeping bass-capable synth presets (default: 0.15).",
    )
    parser.add_argument(
        "--hybrid-min-low-ratio",
        type=float,
        default=0.08,
        help="Minimum 25-400 Hz energy ratio for accepting hybrid presets (default: 0.08).",
    )
    parser.add_argument(
        "--dedup-threshold",
        type=float,
        default=0.975,
        help="Maximum allowed acoustic cosine similarity to existing presets (default: 0.975).",
    )
    parser.add_argument(
        "--min-rms",
        type=float,
        default=1e-3,
        help="Minimum raw RMS loudness required to accept a rendered preset (default: 1e-3).",
    )
    parser.add_argument(
        "--max-hybrid-seed-kb",
        type=int,
        default=4096,
        help="Maximum `.SerumPreset` file size in KB eligible for CBOR hybridization (default: 4096).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of parallel Serum 2 worker processes (default: 1).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible hybridization (default: 42).",
    )
    parser.add_argument(
        "--append",
        action="store_true",
        help="Preserve existing `HYB_*.SerumPreset` files in --output-dir and append new unique hybrids.",
    )
    parser.add_argument(
        "--save-acoustic-index",
        type=Path,
        default=None,
        help="Optional `.npz` path to save an acoustic `PresetIndex` directly from computed embeddings.",
    )
    parser.add_argument(
        "--vst-path",
        type=Path,
        default=None,
        help="Optional override path to Serum2.vst3 (defaults to SERUM_VST_PATH from .env).",
    )
    parser.add_argument(
        "--plugin-name",
        type=str,
        default=None,
        help="Optional VST3 plugin name override (defaults to SERUM_PLUGIN_NAME from .env).",
    )
    parser.add_argument(
        "--backend",
        choices=["pedalboard", "dawdreamer"],
        default="pedalboard",
        help="VST3 host backend (default: pedalboard).",
    )
    args = parser.parse_args(argv)

    expand_preset_library(
        config_path=args.config,
        presets_dir=args.presets_dir,
        extra_presets_dirs=args.extra_presets_dir,
        output_dir=args.output_dir,
        target_hybrids=args.target_hybrids,
        target_total=args.target_total,
        include_bass_capable_synths=not args.no_bass_capable_synths,
        synth_min_low_ratio=args.synth_min_low_ratio,
        hybrid_min_low_ratio=args.hybrid_min_low_ratio,
        dedup_threshold=args.dedup_threshold,
        min_rms=args.min_rms,
        max_hybrid_seed_kb=args.max_hybrid_seed_kb,
        workers=args.workers,
        seed=args.seed,
        append=args.append,
        save_acoustic_index=args.save_acoustic_index,
        vst_path=args.vst_path,
        plugin_name=args.plugin_name,
        backend=args.backend,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
