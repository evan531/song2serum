"""Preset embedding index for audio-similarity preset retrieval + knob refinement.

Renders seed `.SerumPreset` / `.fxp` presets through `SerumHost`, encodes each
2.0s C2 one-shot through `InverseSynthModel.encoder`, L2-normalizes the latent
embeddings, and stores them in a pickle-free `.npz` index for fast cosine
similarity lookup at inference time.

CLI usage:
    python -m src.synth.preset_index --checkpoint checkpoints/best.pt --output data/preset_index.npz
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.audio.normalize import peak_normalize
from src.config import DEFAULT_CONFIG_PATH, EnvSettings, SynthConfig
from src.synth.host import SerumHost, SynthBackend, discover_presets


@dataclass(frozen=True)
class PresetMatch:
    """Single nearest-neighbor preset match returned by `PresetIndex.query()`."""

    preset_path: Path
    score: float
    rank: int


def _l2_normalize_rows(matrix: np.ndarray) -> np.ndarray:
    arr = np.asarray(matrix, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D embeddings array of shape (N, D), got shape {arr.shape}.")
    if arr.shape[0] == 0:
        return arr
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return (arr / np.maximum(norms, 1e-8)).astype(np.float32, copy=False)


class PresetIndex:
    """In-memory L2-normalized embedding index over Serum 2 preset files."""

    def __init__(
        self,
        preset_paths: list[str] | list[Path],
        embeddings: np.ndarray,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.preset_paths: list[str] = [str(p) for p in preset_paths]
        self.embeddings: np.ndarray = _l2_normalize_rows(embeddings)
        if len(self.preset_paths) != self.embeddings.shape[0]:
            raise ValueError(
                f"Mismatch between preset_paths ({len(self.preset_paths)}) "
                f"and embeddings rows ({self.embeddings.shape[0]})."
            )
        self.metadata: dict[str, Any] = dict(metadata or {})

    def __len__(self) -> int:
        return len(self.preset_paths)

    def save(self, path: Path | str) -> Path:
        """Save index to a compressed `.npz` file without pickle objects."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        preset_paths_json = np.array(json.dumps(self.preset_paths), dtype=np.str_)
        metadata_json = np.array(json.dumps(self.metadata), dtype=np.str_)
        with out_path.open("wb") as fh:
            np.savez_compressed(
                fh,
                embeddings=self.embeddings.astype(np.float32, copy=False),
                preset_paths_json=preset_paths_json,
                metadata_json=metadata_json,
            )
        return out_path

    @classmethod
    def load(cls, path: Path | str) -> "PresetIndex":
        """Load a `PresetIndex` from a `.npz` file using `allow_pickle=False`."""
        in_path = Path(path)
        if not in_path.exists():
            raise FileNotFoundError(f"Preset index not found: {in_path}")

        with np.load(str(in_path), allow_pickle=False) as data:
            embeddings = np.asarray(data["embeddings"], dtype=np.float32)

            raw_paths = data["preset_paths_json"].item()
            if isinstance(raw_paths, bytes):
                raw_paths = raw_paths.decode("utf-8")
            preset_paths = json.loads(str(raw_paths))

            metadata: dict[str, Any] = {}
            if "metadata_json" in data:
                raw_meta = data["metadata_json"].item()
                if isinstance(raw_meta, bytes):
                    raw_meta = raw_meta.decode("utf-8")
                metadata = json.loads(str(raw_meta))

        return cls(
            preset_paths=preset_paths,
            embeddings=embeddings,
            metadata=metadata,
        )

    def query(
        self,
        embedding: np.ndarray | torch.Tensor,
        top_k: int = 3,
    ) -> list[PresetMatch]:
        """Return the top-K presets sorted descending by cosine similarity."""
        if len(self.preset_paths) == 0 or top_k <= 0:
            return []

        if isinstance(embedding, torch.Tensor):
            q = embedding.detach().cpu().numpy()
        else:
            q = np.asarray(embedding)

        q = np.asarray(q, dtype=np.float32).reshape(-1)
        if q.shape[0] != self.embeddings.shape[1]:
            raise ValueError(
                f"Query embedding dim ({q.shape[0]}) does not match index dim "
                f"({self.embeddings.shape[1]})."
            )

        q_norm = q / max(float(np.linalg.norm(q)), 1e-8)
        scores = self.embeddings @ q_norm

        k = min(int(top_k), len(self.preset_paths))
        top_indices = np.argsort(-scores)[:k]

        return [
            PresetMatch(
                preset_path=Path(self.preset_paths[int(idx)]),
                score=float(scores[int(idx)]),
                rank=rank,
            )
            for rank, idx in enumerate(top_indices, start=1)
        ]


def _encode_batch(
    encoder: Any,
    audios: list[np.ndarray],
    device: str,
) -> list[np.ndarray]:
    if not audios:
        return []
    batch_tensor = torch.from_numpy(np.stack(audios, axis=0)).to(
        device=device, dtype=torch.float32
    )
    with torch.no_grad():
        embs = encoder(batch_tensor).detach().cpu().numpy().astype(np.float32)
    norms = np.maximum(np.linalg.norm(embs, axis=1, keepdims=True), 1e-8)
    embs = embs / norms
    return [embs[i] for i in range(embs.shape[0])]


def _index_worker_entry(payload: dict[str, Any]) -> dict[str, Any]:
    """Top-level Windows spawn-safe worker for parallel preset rendering & encoding."""
    from src.pipeline import load_inverse_synth_checkpoint

    # Prevent PyTorch OpenMP thread oversubscription across parallel VST workers
    torch.set_num_threads(1)

    worker_id = int(payload["worker_id"])
    preset_paths = [Path(p) for p in payload["preset_paths"]]
    min_rms = float(payload["min_rms"])
    batch_size = int(payload["encode_batch_size"])
    device = str(payload["device"])

    model, cfg = load_inverse_synth_checkpoint(
        checkpoint_path=Path(payload["checkpoint_path"]),
        device=device,
        explicit_config_path=(
            Path(payload["config_path"]) if payload["config_path"] else None
        ),
    )
    host = SerumHost(
        vst_path=Path(payload["vst_path"]),
        sample_rate=cfg.audio_contract.sample_rate,
        backend=payload["backend"],
        plugin_name=payload["plugin_name"],
    )

    indexed_paths: list[str] = []
    embeddings_list: list[np.ndarray] = []
    pending_paths: list[str] = []
    pending_audios: list[np.ndarray] = []
    skipped_load = 0
    skipped_invalid = 0
    skipped_silent = 0

    t0 = time.perf_counter()
    for idx, preset_path in enumerate(preset_paths, start=1):
        try:
            loaded_ok = host.load_preset(preset_path)
        except Exception:
            loaded_ok = False
        if not loaded_ok:
            skipped_load += 1
            continue

        audio = host.render_note(contract=cfg.audio_contract, normalize=False)
        if not np.all(np.isfinite(audio)):
            skipped_invalid += 1
            continue

        rms = float(np.sqrt(np.mean(np.square(audio, dtype=np.float64))))
        if rms < min_rms:
            skipped_silent += 1
            continue

        audio, _ = peak_normalize(audio, target_peak=0.99)
        pending_paths.append(str(preset_path))
        pending_audios.append(np.asarray(audio, dtype=np.float32))

        if len(pending_audios) >= batch_size:
            embeddings_list.extend(_encode_batch(model.encoder, pending_audios, device))
            indexed_paths.extend(pending_paths)
            pending_audios.clear()
            pending_paths.clear()

        if idx % 50 == 0:
            elapsed = time.perf_counter() - t0
            rate = idx / max(elapsed, 1e-6)
            print(
                f"  [Worker {worker_id:02d}] {idx}/{len(preset_paths)} presets "
                f"({rate:.1f}/s)",
                flush=True,
            )

    if pending_audios:
        embeddings_list.extend(_encode_batch(model.encoder, pending_audios, device))
        indexed_paths.extend(pending_paths)

    elapsed = time.perf_counter() - t0
    emb_arr = (
        np.stack(embeddings_list, axis=0).astype(np.float32)
        if embeddings_list
        else np.empty((0, 0), dtype=np.float32)
    )
    return {
        "worker_id": worker_id,
        "indexed_paths": indexed_paths,
        "embeddings": emb_arr,
        "skipped_load": skipped_load,
        "skipped_invalid": skipped_invalid,
        "skipped_silent": skipped_silent,
        "elapsed_sec": elapsed,
    }


def build_preset_index(
    checkpoint_path: Path | str,
    output_path: Path | str,
    presets_dir: Path | str | None = None,
    config_path: Path | str | None = None,
    vst_path: Path | str | None = None,
    plugin_name: str | None = None,
    backend: SynthBackend = "pedalboard",
    use_keyword_filter: bool = True,
    max_presets: int | None = None,
    min_rms: float = 1e-4,
    device: str | None = None,
    workers: int = 1,
    encode_batch_size: int = 16,
    host: SerumHost | None = None,
    model: Any | None = None,
    config: SynthConfig | None = None,
) -> PresetIndex:
    """Render seed presets through Serum 2, encode them, and save a `PresetIndex`."""
    from src.pipeline import load_inverse_synth_checkpoint

    t_start = time.perf_counter()
    env = EnvSettings.from_env()
    resolved_device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    if model is None:
        loaded_model, cfg = load_inverse_synth_checkpoint(
            checkpoint_path=Path(checkpoint_path),
            device=resolved_device,
            explicit_config=config,
            explicit_config_path=Path(config_path) if config_path is not None else None,
        )
    else:
        loaded_model = model
        if config is not None:
            cfg = config
        elif config_path is not None:
            cfg = SynthConfig.from_json(config_path)
        elif hasattr(model, "config") and isinstance(model.config, SynthConfig):
            cfg = model.config
        else:
            cfg = SynthConfig.from_json(DEFAULT_CONFIG_PATH)
        loaded_model.eval()

    resolved_presets_dir = Path(presets_dir) if presets_dir is not None else env.presets_dir
    keywords = cfg.preset_filter_keywords if use_keyword_filter else None
    all_presets = discover_presets(resolved_presets_dir, keywords=keywords)

    # Pre-skip legacy .fxp files when using pedalboard + Serum 2 so worker splits are even
    skipped_load = 0
    if backend == "pedalboard" and host is None:
        presets = [p for p in all_presets if p.suffix.lower() in {".serumpreset", ".vstpreset"}]
        skipped_load = len(all_presets) - len(presets)
        if skipped_load > 0:
            print(
                f"Skipping {skipped_load} legacy .fxp presets (indexing {len(presets)} Serum 2 presets)."
            )
    else:
        presets = all_presets

    if max_presets is not None and max_presets > 0:
        presets = presets[: int(max_presets)]

    if not presets:
        raise FileNotFoundError(
            f"No loadable presets found in '{resolved_presets_dir}' "
            f"(discovered={len(all_presets)}, keyword_filter={use_keyword_filter})."
        )

    indexed_paths: list[str] = []
    embeddings_list: list[np.ndarray] = []
    skipped_invalid = 0
    skipped_silent = 0

    resolved_vst = Path(vst_path) if vst_path is not None else env.serum_vst_path
    resolved_plugin_name = plugin_name if plugin_name is not None else env.serum_plugin_name

    # Parallel path when workers > 1 and no pre-constructed host/model was injected
    if workers > 1 and host is None and model is None and len(presets) >= 2:
        num_workers = max(1, min(int(workers), len(presets)))
        worker_device = "cpu" if device is None else device
        print(
            f"Indexing {len(presets)} Serum 2 presets across {num_workers} parallel workers "
            f"(encoder device='{worker_device}')..."
        )
        ctx = multiprocessing.get_context("spawn")
        per_worker_results: list[dict[str, Any]] = []
        with ProcessPoolExecutor(max_workers=num_workers, mp_context=ctx) as pool:
            futures = []
            for w_idx in range(num_workers):
                # Round-robin slice balances heavy/light presets across workers
                slice_paths = presets[w_idx::num_workers]
                payload = {
                    "worker_id": w_idx,
                    "preset_paths": [str(p) for p in slice_paths],
                    "checkpoint_path": str(checkpoint_path),
                    "config_path": str(config_path) if config_path is not None else None,
                    "vst_path": str(resolved_vst),
                    "plugin_name": resolved_plugin_name,
                    "backend": backend,
                    "min_rms": min_rms,
                    "encode_batch_size": max(1, int(encode_batch_size)),
                    "device": worker_device,
                }
                futures.append(pool.submit(_index_worker_entry, payload))

            for fut in as_completed(futures):
                res = fut.result()
                per_worker_results.append(res)
                rate = len(res["indexed_paths"]) / max(res["elapsed_sec"], 1e-6)
                print(
                    f"  Worker {res['worker_id']:02d} done: {len(res['indexed_paths'])} indexed "
                    f"in {res['elapsed_sec']:.1f}s ({rate:.1f}/s)"
                )

        per_worker_results.sort(key=lambda r: r["worker_id"])
        for res in per_worker_results:
            skipped_load += int(res["skipped_load"])
            skipped_invalid += int(res["skipped_invalid"])
            skipped_silent += int(res["skipped_silent"])
            if res["indexed_paths"]:
                indexed_paths.extend(res["indexed_paths"])
                embeddings_list.append(res["embeddings"])

        embeddings_arr = (
            np.concatenate(embeddings_list, axis=0).astype(np.float32)
            if embeddings_list
            else np.empty((0, 0), dtype=np.float32)
        )
    else:
        if host is None:
            host = SerumHost(
                vst_path=resolved_vst,
                sample_rate=cfg.audio_contract.sample_rate,
                backend=backend,
                plugin_name=resolved_plugin_name,
            )

        try:
            from tqdm import tqdm

            iterator = tqdm(presets, desc="Indexing presets", unit="preset")
        except ImportError:
            iterator = presets

        pending_paths: list[str] = []
        pending_audios: list[np.ndarray] = []
        batch_sz = max(1, int(encode_batch_size))

        for preset_path in iterator:
            try:
                loaded_ok = host.load_preset(preset_path)
            except Exception:
                loaded_ok = False
            if not loaded_ok:
                skipped_load += 1
                continue

            audio = host.render_note(contract=cfg.audio_contract, normalize=False)
            if not np.all(np.isfinite(audio)):
                skipped_invalid += 1
                continue

            rms = float(np.sqrt(np.mean(np.square(audio, dtype=np.float64))))
            if rms < min_rms:
                skipped_silent += 1
                continue

            audio, _ = peak_normalize(audio, target_peak=0.99)
            pending_paths.append(str(preset_path))
            pending_audios.append(np.asarray(audio, dtype=np.float32))

            if len(pending_audios) >= batch_sz:
                embeddings_list.extend(_encode_batch(loaded_model.encoder, pending_audios, resolved_device))
                indexed_paths.extend(pending_paths)
                pending_audios.clear()
                pending_paths.clear()

        if pending_audios:
            embeddings_list.extend(_encode_batch(loaded_model.encoder, pending_audios, resolved_device))
            indexed_paths.extend(pending_paths)

        embeddings_arr = (
            np.stack(embeddings_list, axis=0).astype(np.float32)
            if embeddings_list
            else np.empty((0, 0), dtype=np.float32)
        )

    if len(indexed_paths) == 0:
        raise RuntimeError(
            f"Failed to index any presets from '{resolved_presets_dir}' "
            f"(discovered={len(all_presets)}, skipped_load={skipped_load}, "
            f"skipped_silent={skipped_silent}, skipped_invalid={skipped_invalid})."
        )

    elapsed_total = time.perf_counter() - t_start
    unique_count = int(len(np.unique(np.round(embeddings_arr, 4), axis=0)))
    print(
        f"Indexed {len(indexed_paths)} presets ({unique_count} unique embeddings) "
        f"in {elapsed_total:.1f}s ({len(indexed_paths) / max(elapsed_total, 1e-6):.1f} presets/s) | "
        f"skipped_load={skipped_load}, skipped_silent={skipped_silent}, skipped_invalid={skipped_invalid}"
    )

    index = PresetIndex(
        preset_paths=indexed_paths,
        embeddings=embeddings_arr,
        metadata={
            "checkpoint": str(checkpoint_path),
            "presets_dir": str(resolved_presets_dir),
            "instrument": cfg.instrument,
            "schema_version": cfg.schema_version,
            "sample_rate": cfg.audio_contract.sample_rate,
            "use_keyword_filter": use_keyword_filter,
            "num_discovered": len(all_presets),
            "num_indexed": len(indexed_paths),
            "unique_embeddings": unique_count,
            "skipped_load": skipped_load,
            "skipped_silent": skipped_silent,
            "skipped_invalid": skipped_invalid,
        },
    )
    index.save(output_path)
    return index


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build a Serum 2 preset embedding index for similarity retrieval."
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Path to trained InverseSynthModel `.pt` checkpoint.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/preset_index.npz"),
        help="Output `.npz` path for the saved PresetIndex (default: data/preset_index.npz).",
    )
    parser.add_argument(
        "--presets-dir",
        type=Path,
        default=None,
        help="Directory to scan recursively for `.SerumPreset` / `.fxp` files (defaults to PRESETS_DIR from .env).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional explicit parameter schema JSON (defaults to checkpoint config_dict).",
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
        help="VST3 host backend for preset rendering (default: pedalboard).",
    )
    parser.add_argument(
        "--no-keyword-filter",
        action="store_true",
        help="Disable instrument keyword filtering and index all discovered presets.",
    )
    parser.add_argument(
        "--max-presets",
        type=int,
        default=None,
        help="Optional maximum number of discovered presets to index (useful for quick testing).",
    )
    parser.add_argument(
        "--min-rms",
        type=float,
        default=1e-4,
        help="Minimum RMS threshold to skip silent presets (default: 1e-4).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Torch device override (e.g. 'cuda' or 'cpu').",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of parallel Serum 2 worker processes (e.g. 6-8 on multi-core CPUs).",
    )
    parser.add_argument(
        "--encode-batch-size",
        type=int,
        default=16,
        help="Batch size for AudioEncoder inference per worker (default: 16).",
    )
    args = parser.parse_args(argv)

    index = build_preset_index(
        checkpoint_path=args.checkpoint,
        output_path=args.output,
        presets_dir=args.presets_dir,
        config_path=args.config,
        vst_path=args.vst_path,
        plugin_name=args.plugin_name,
        backend=args.backend,
        use_keyword_filter=not args.no_keyword_filter,
        max_presets=args.max_presets,
        min_rms=args.min_rms,
        device=args.device,
        workers=args.workers,
        encode_batch_size=args.encode_batch_size,
    )
    print(
        f"Saved PresetIndex with {len(index)} presets "
        f"(dim={index.embeddings.shape[1]}) to: {args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
