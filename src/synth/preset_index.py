"""Preset embedding index for audio-similarity preset retrieval + knob refinement.

Renders seed `.SerumPreset` / `.fxp` presets through `SerumHost`, encodes each
2.0s C2 one-shot through either `InverseSynthModel.encoder` (`--embedder synth`)
or a pretrained LAION-CLAP audio encoder (`--embedder clap`), L2-normalizes the
embeddings, and stores them in a pickle-free `.npz` index for fast cosine
similarity lookup at inference time.

CLI usage:
    python -m src.synth.preset_index --checkpoint checkpoints/best.pt --output data/preset_index.npz
    python -m src.synth.preset_index --embedder clap --workers 6 --output data/preset_index_clap.npz
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
import multiprocessing
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Sequence

import numpy as np
import torch

from src.audio.normalize import peak_normalize
from src.config import AudioContract, DEFAULT_CONFIG_PATH, EnvSettings, SynthConfig
from src.model.acoustic_encoder import AcousticAudioEmbedder
from src.model.ast_encoder import ASTAudioEmbedder, DEFAULT_AST_MODEL_ID
from src.model.clap_encoder import ClapAudioEmbedder, DEFAULT_CLAP_MODEL_ID
from src.synth.host import (
    SerumHost,
    SynthBackend,
    discover_presets,
    load_preset_manifest,
)

EmbedderType = Literal["synth", "clap", "acoustic", "ast"]


def is_hybrid_preset(path: Path | str) -> bool:
    """Return True if `path` is a generated CBOR hybrid preset (`HYB_*.SerumPreset`)."""
    return Path(path).name.upper().startswith("HYB_")


def _parse_midi_notes(raw: str | Sequence[int] | None, default_note: int) -> list[int]:
    """Parse a comma-separated string or int sequence of MIDI notes into a unique ordered list."""
    if raw is None:
        return [int(default_note)]
    if isinstance(raw, str):
        parts = [p.strip() for p in raw.split(",") if p.strip()]
        notes = [int(p) for p in parts]
    else:
        notes = [int(n) for n in raw]
    seen: set[int] = set()
    unique: list[int] = []
    for n in notes:
        if not (0 <= n <= 127):
            raise ValueError(f"MIDI note out of range [0, 127]: {n}")
        if n not in seen:
            seen.add(n)
            unique.append(n)
    return unique or [int(default_note)]


def _render_note_at_midi(
    host: SerumHost,
    contract: AudioContract,
    midi_note: int,
) -> np.ndarray:
    """Render one note at `midi_note`, falling back cleanly for mock hosts without `midi_note`."""
    try:
        return host.render_note(contract=contract, midi_note=midi_note, normalize=False)
    except TypeError:
        return host.render_note(contract=contract, normalize=False)


@dataclass(frozen=True)
class PresetMatch:
    """Single nearest-neighbor preset match returned by `PresetIndex.query()`."""

    preset_path: Path
    score: float
    rank: int
    midi_note: int | None = None
    is_hybrid: bool = False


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
        midi_notes: Sequence[int] | np.ndarray | None = None,
    ) -> None:
        self.preset_paths: list[str] = [str(p) for p in preset_paths]
        self.embeddings: np.ndarray = _l2_normalize_rows(embeddings)
        if len(self.preset_paths) != self.embeddings.shape[0]:
            raise ValueError(
                f"Mismatch between preset_paths ({len(self.preset_paths)}) "
                f"and embeddings rows ({self.embeddings.shape[0]})."
            )
        self.midi_notes: np.ndarray | None = None
        if midi_notes is not None:
            notes_arr = np.asarray(midi_notes, dtype=np.int32).reshape(-1)
            if notes_arr.shape[0] != len(self.preset_paths):
                raise ValueError(
                    f"Mismatch between midi_notes ({notes_arr.shape[0]}) "
                    f"and preset_paths ({len(self.preset_paths)})."
                )
            self.midi_notes = notes_arr
        self.metadata: dict[str, Any] = dict(metadata or {})

    def __len__(self) -> int:
        return len(self.preset_paths)

    def save(self, path: Path | str) -> Path:
        """Save index to a compressed `.npz` file without pickle objects."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        preset_paths_json = np.array(json.dumps(self.preset_paths), dtype=np.str_)
        metadata_json = np.array(json.dumps(self.metadata), dtype=np.str_)
        arrays: dict[str, np.ndarray] = {
            "embeddings": self.embeddings.astype(np.float32, copy=False),
            "preset_paths_json": preset_paths_json,
            "metadata_json": metadata_json,
        }
        if self.midi_notes is not None:
            arrays["midi_notes"] = self.midi_notes.astype(np.int32, copy=False)
        with out_path.open("wb") as fh:
            np.savez_compressed(fh, **arrays)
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

            midi_notes: np.ndarray | None = None
            if "midi_notes" in data:
                midi_notes = np.asarray(data["midi_notes"], dtype=np.int32)

        return cls(
            preset_paths=preset_paths,
            embeddings=embeddings,
            metadata=metadata,
            midi_notes=midi_notes,
        )

    def query(
        self,
        embedding: np.ndarray | torch.Tensor,
        top_k: int = 3,
        real_min_fraction: float = 0.0,
    ) -> list[PresetMatch]:
        """Return the top-K unique presets sorted descending by cosine similarity.

        For multi-pitch indexes (multiple rows per preset rendered at different
        MIDI notes), keeps each preset's highest-scoring register match so a
        single preset is never returned twice.

        When `real_min_fraction > 0` and the index mixes real human-designed
        presets with generated `HYB_*` hybrids, reserves at least
        `ceil(top_k * real_min_fraction)` slots for top-scoring real presets
        (or returns only real presets when `real_min_fraction >= 1.0`).
        """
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
                f"({self.embeddings.shape[1]}). If AcousticAudioEmbedder was upgraded, "
                "rebuild your index with `python -m src.synth.preset_index --preset-manifest "
                "data/expanded_presets/catalog.json --embedder acoustic --workers 6 --output <index.npz>`."
            )

        q_norm = q / max(float(np.linalg.norm(q)), 1e-8)
        scores = self.embeddings @ q_norm

        # Deduplicate multi-pitch rows by preset_path, keeping best-scoring MIDI note per preset
        order = np.argsort(-scores)
        deduped: list[tuple[str, float, int | None, bool]] = []
        seen_paths: set[str] = set()
        for raw_idx in order:
            i = int(raw_idx)
            p_str = self.preset_paths[i]
            if p_str in seen_paths:
                continue
            seen_paths.add(p_str)
            mn = int(self.midi_notes[i]) if self.midi_notes is not None else None
            deduped.append((p_str, float(scores[i]), mn, is_hybrid_preset(p_str)))

        k = min(int(top_k), len(deduped))
        frac = float(np.clip(real_min_fraction, 0.0, 1.0))

        if frac > 0.0:
            real_items = [item for item in deduped if not item[3]]
            if real_items:
                if frac >= 1.0:
                    selected = real_items[:k]
                else:
                    min_real = min(len(real_items), int(math.ceil(k * frac)))
                    selected = list(real_items[:min_real])
                    chosen = {item[0] for item in selected}
                    for item in deduped:
                        if len(selected) >= k:
                            break
                        if item[0] not in chosen:
                            selected.append(item)
                            chosen.add(item[0])
                    selected.sort(key=lambda item: -item[1])
            else:
                selected = deduped[:k]
        else:
            selected = deduped[:k]

        return [
            PresetMatch(
                preset_path=Path(p_str),
                score=score,
                rank=rank,
                midi_note=mn,
                is_hybrid=is_hyb,
            )
            for rank, (p_str, score, mn, is_hyb) in enumerate(selected, start=1)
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


def _contract_to_dict(contract: AudioContract) -> dict[str, Any]:
    return {
        "sample_rate": contract.sample_rate,
        "duration_sec": contract.duration_sec,
        "channels": contract.channels,
        "target_midi_note": contract.target_midi_note,
        "target_note_name": contract.target_note_name,
        "note_duration_sec": contract.note_duration_sec,
        "midi_velocity": contract.midi_velocity,
    }


def _contract_from_dict(raw: dict[str, Any]) -> AudioContract:
    return AudioContract(
        sample_rate=int(raw["sample_rate"]),
        duration_sec=float(raw["duration_sec"]),
        channels=int(raw["channels"]),
        target_midi_note=int(raw["target_midi_note"]),
        target_note_name=str(raw["target_note_name"]),
        note_duration_sec=float(raw["note_duration_sec"]),
        midi_velocity=int(raw["midi_velocity"]),
    )


def _index_worker_entry(payload: dict[str, Any]) -> dict[str, Any]:
    """Top-level Windows spawn-safe worker for parallel preset rendering & encoding."""
    # Prevent PyTorch OpenMP thread oversubscription across parallel VST workers
    torch.set_num_threads(1)

    worker_id = int(payload["worker_id"])
    # Stagger Serum 2 worker startup so parallel VST3 loads don't spike CPU/RAM simultaneously
    if worker_id > 0:
        time.sleep(worker_id * 0.4)

    embedder = str(payload.get("embedder", "synth"))
    preset_paths = [Path(p) for p in payload["preset_paths"]]
    min_rms = float(payload["min_rms"])

    if embedder == "acoustic":
        contract = _contract_from_dict(payload["audio_contract"])
        midi_notes = _parse_midi_notes(
            payload.get("midi_notes"), default_note=contract.target_midi_note
        )
        host = SerumHost(
            vst_path=Path(payload["vst_path"]),
            sample_rate=contract.sample_rate,
            backend=payload["backend"],
            plugin_name=payload["plugin_name"],
        )
        ac_embedder = AcousticAudioEmbedder(
            sample_rate=contract.sample_rate,
            duration_sec=contract.duration_sec,
        )

        indexed_paths: list[str] = []
        indexed_midi_notes: list[int] = []
        embeddings_list: list[np.ndarray] = []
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

            for note in midi_notes:
                audio = _render_note_at_midi(host, contract, note)
                if not np.all(np.isfinite(audio)):
                    skipped_invalid += 1
                    continue

                rms = float(np.sqrt(np.mean(np.square(audio, dtype=np.float64))))
                if rms < min_rms:
                    skipped_silent += 1
                    continue

                audio, _ = peak_normalize(audio, target_peak=0.99)
                emb = ac_embedder.encode([audio], sample_rate=contract.sample_rate)[0]
                indexed_paths.append(str(preset_path))
                indexed_midi_notes.append(int(note))
                embeddings_list.append(emb)

            if idx % 50 == 0:
                elapsed = time.perf_counter() - t0
                rate = idx / max(elapsed, 1e-6)
                print(
                    f"  [Worker {worker_id:02d}] {idx}/{len(preset_paths)} presets "
                    f"({rate:.1f}/s)",
                    flush=True,
                )

        elapsed = time.perf_counter() - t0
        emb_arr = (
            np.stack(embeddings_list, axis=0).astype(np.float32)
            if embeddings_list
            else np.empty((0, 0), dtype=np.float32)
        )
        return {
            "worker_id": worker_id,
            "indexed_paths": indexed_paths,
            "indexed_midi_notes": indexed_midi_notes,
            "embeddings": emb_arr,
            "skipped_load": skipped_load,
            "skipped_invalid": skipped_invalid,
            "skipped_silent": skipped_silent,
            "elapsed_sec": elapsed,
        }

    if embedder in ("clap", "ast"):
        contract = _contract_from_dict(payload["audio_contract"])
        midi_notes = _parse_midi_notes(
            payload.get("midi_notes"), default_note=contract.target_midi_note
        )
        host = SerumHost(
            vst_path=Path(payload["vst_path"]),
            sample_rate=contract.sample_rate,
            backend=payload["backend"],
            plugin_name=payload["plugin_name"],
        )

        indexed_paths = []
        indexed_midi_notes = []
        pcm_list: list[np.ndarray] = []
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

            for note in midi_notes:
                audio = _render_note_at_midi(host, contract, note)
                if not np.all(np.isfinite(audio)):
                    skipped_invalid += 1
                    continue

                rms = float(np.sqrt(np.mean(np.square(audio, dtype=np.float64))))
                if rms < min_rms:
                    skipped_silent += 1
                    continue

                audio, _ = peak_normalize(audio, target_peak=0.99)
                pcm = np.clip(np.round(audio * 32767.0), -32768, 32767).astype(np.int16)
                indexed_paths.append(str(preset_path))
                indexed_midi_notes.append(int(note))
                pcm_list.append(pcm)

            if idx % 50 == 0:
                elapsed = time.perf_counter() - t0
                rate = idx / max(elapsed, 1e-6)
                print(
                    f"  [Worker {worker_id:02d}] {idx}/{len(preset_paths)} presets "
                    f"({rate:.1f}/s)",
                    flush=True,
                )

        elapsed = time.perf_counter() - t0
        pcm_arr = (
            np.stack(pcm_list, axis=0).astype(np.int16)
            if pcm_list
            else np.empty((0, contract.num_samples), dtype=np.int16)
        )
        return {
            "worker_id": worker_id,
            "indexed_paths": indexed_paths,
            "indexed_midi_notes": indexed_midi_notes,
            "pcm_audio": pcm_arr,
            "skipped_load": skipped_load,
            "skipped_invalid": skipped_invalid,
            "skipped_silent": skipped_silent,
            "elapsed_sec": elapsed,
        }

    from src.pipeline import load_inverse_synth_checkpoint

    batch_size = int(payload["encode_batch_size"])
    device = str(payload["device"])

    model, cfg = load_inverse_synth_checkpoint(
        checkpoint_path=Path(payload["checkpoint_path"]),
        device=device,
        explicit_config_path=(
            Path(payload["config_path"]) if payload["config_path"] else None
        ),
    )
    midi_notes = _parse_midi_notes(
        payload.get("midi_notes"), default_note=cfg.audio_contract.target_midi_note
    )
    host = SerumHost(
        vst_path=Path(payload["vst_path"]),
        sample_rate=cfg.audio_contract.sample_rate,
        backend=payload["backend"],
        plugin_name=payload["plugin_name"],
    )

    indexed_paths = []
    indexed_midi_notes = []
    embeddings_list: list[np.ndarray] = []
    pending_paths: list[str] = []
    pending_notes: list[int] = []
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

        for note in midi_notes:
            audio = _render_note_at_midi(host, cfg.audio_contract, note)
            if not np.all(np.isfinite(audio)):
                skipped_invalid += 1
                continue

            rms = float(np.sqrt(np.mean(np.square(audio, dtype=np.float64))))
            if rms < min_rms:
                skipped_silent += 1
                continue

            audio, _ = peak_normalize(audio, target_peak=0.99)
            pending_paths.append(str(preset_path))
            pending_notes.append(int(note))
            pending_audios.append(np.asarray(audio, dtype=np.float32))

            if len(pending_audios) >= batch_size:
                embeddings_list.extend(_encode_batch(model.encoder, pending_audios, device))
                indexed_paths.extend(pending_paths)
                indexed_midi_notes.extend(pending_notes)
                pending_audios.clear()
                pending_paths.clear()
                pending_notes.clear()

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
        indexed_midi_notes.extend(pending_notes)

    elapsed = time.perf_counter() - t0
    emb_arr = (
        np.stack(embeddings_list, axis=0).astype(np.float32)
        if embeddings_list
        else np.empty((0, 0), dtype=np.float32)
    )
    return {
        "worker_id": worker_id,
        "indexed_paths": indexed_paths,
        "indexed_midi_notes": indexed_midi_notes,
        "embeddings": emb_arr,
        "skipped_load": skipped_load,
        "skipped_invalid": skipped_invalid,
        "skipped_silent": skipped_silent,
        "elapsed_sec": elapsed,
    }


def build_preset_index(
    checkpoint_path: Path | str | None = None,
    output_path: Path | str = Path("data/preset_index.npz"),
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
    embedder: EmbedderType = "synth",
    clap_model_id: str = DEFAULT_CLAP_MODEL_ID,
    clap_embedder: ClapAudioEmbedder | None = None,
    ast_model_id: str = DEFAULT_AST_MODEL_ID,
    ast_embedder: ASTAudioEmbedder | None = None,
    extra_presets_dirs: Sequence[Path | str] | None = None,
    preset_manifest: Path | str | None = None,
    midi_notes: Sequence[int] | str | None = None,
    real_only: bool = False,
) -> PresetIndex:
    """Render seed presets through Serum 2, encode them, and save a `PresetIndex`."""
    if embedder not in ("synth", "clap", "acoustic", "ast"):
        raise ValueError(
            f"Unsupported embedder '{embedder}'. Expected 'ast', 'acoustic', 'clap', or 'synth'."
        )

    t_start = time.perf_counter()
    env = EnvSettings.from_env()
    resolved_device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    loaded_model: Any | None = None
    active_clap: ClapAudioEmbedder | None = None
    active_ast: ASTAudioEmbedder | None = None
    active_acoustic: AcousticAudioEmbedder | None = None

    if embedder == "synth":
        from src.pipeline import load_inverse_synth_checkpoint

        if model is None:
            if checkpoint_path is None:
                raise ValueError(
                    "`checkpoint_path` is required when `embedder='synth'` "
                    "(unless a pre-built `model` is provided)."
                )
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
    else:
        if config is not None:
            cfg = config
        elif config_path is not None:
            cfg = SynthConfig.from_json(config_path)
        else:
            cfg = SynthConfig.from_json(DEFAULT_CONFIG_PATH)
        if embedder == "clap":
            active_clap = clap_embedder or ClapAudioEmbedder(
                model_id=clap_model_id,
                device=resolved_device,
            )
        elif embedder == "ast":
            active_ast = ast_embedder or ASTAudioEmbedder(
                model_id=ast_model_id,
                device=resolved_device,
                batch_size=max(1, int(encode_batch_size)),
            )
        else:
            active_acoustic = AcousticAudioEmbedder(
                sample_rate=cfg.audio_contract.sample_rate,
                duration_sec=cfg.audio_contract.duration_sec,
            )

    resolved_presets_dir = Path(presets_dir) if presets_dir is not None else env.presets_dir
    extra_dirs = [Path(d) for d in (extra_presets_dirs or []) if d is not None]
    resolved_manifest = Path(preset_manifest) if preset_manifest is not None else None

    if resolved_manifest is not None:
        if real_only:
            raw_cat = json.loads(resolved_manifest.read_text(encoding="utf-8"))
            if isinstance(raw_cat, dict) and raw_cat.get("real_bass_presets"):
                all_presets = [
                    Path(p) for p in raw_cat["real_bass_presets"] if Path(p).exists()
                ]
            else:
                all_presets = [
                    p for p in load_preset_manifest(resolved_manifest) if not is_hybrid_preset(p)
                ]
        else:
            all_presets = load_preset_manifest(resolved_manifest)
        source_desc = str(resolved_manifest)
    else:
        keywords = cfg.preset_filter_keywords if use_keyword_filter else None
        exclude_keywords = cfg.preset_exclude_keywords if use_keyword_filter else None
        search_dirs: list[Path] = [resolved_presets_dir, *extra_dirs]
        all_presets = discover_presets(
            search_dirs, keywords=keywords, exclude_keywords=exclude_keywords
        )
        if real_only:
            all_presets = [p for p in all_presets if not is_hybrid_preset(p)]
        source_desc = (
            str(resolved_presets_dir)
            if not extra_dirs
            else ", ".join(str(d) for d in search_dirs)
        )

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
            f"No loadable presets found in '{source_desc}' "
            f"(discovered={len(all_presets)}, keyword_filter={use_keyword_filter if resolved_manifest is None else False})."
        )

    resolved_midi_notes = _parse_midi_notes(
        midi_notes, default_note=cfg.audio_contract.target_midi_note
    )
    indexed_paths: list[str] = []
    indexed_midi_notes: list[int] = []
    skipped_invalid = 0
    skipped_silent = 0
    batch_sz = max(1, int(encode_batch_size))

    resolved_vst = Path(vst_path) if vst_path is not None else env.serum_vst_path
    resolved_plugin_name = plugin_name if plugin_name is not None else env.serum_plugin_name

    # Parallel path for CLAP & AST: workers only run SerumHost (returning int16 PCM) and the
    # main process loads ONE HuggingFace audio encoder and batch-encodes all clips cleanly.
    if embedder in ("clap", "ast") and workers > 1 and host is None and len(presets) >= 2:
        num_workers = max(1, min(int(workers), len(presets)))
        enc_label = "AST" if embedder == "ast" else "CLAP"
        print(
            f"Rendering {len(presets)} Serum 2 presets x {len(resolved_midi_notes)} pitch(es) "
            f"{resolved_midi_notes} across {num_workers} parallel workers "
            f"({enc_label} encoding in main process on '{resolved_device}')..."
        )
        ctx = multiprocessing.get_context("spawn")
        per_worker_results: list[dict[str, Any]] = []
        contract_dict = _contract_to_dict(cfg.audio_contract)
        with ProcessPoolExecutor(max_workers=num_workers, mp_context=ctx) as pool:
            futures = []
            for w_idx in range(num_workers):
                slice_paths = presets[w_idx::num_workers]
                payload = {
                    "embedder": embedder,
                    "worker_id": w_idx,
                    "preset_paths": [str(p) for p in slice_paths],
                    "audio_contract": contract_dict,
                    "midi_notes": resolved_midi_notes,
                    "vst_path": str(resolved_vst),
                    "plugin_name": resolved_plugin_name,
                    "backend": backend,
                    "min_rms": min_rms,
                }
                futures.append(pool.submit(_index_worker_entry, payload))

            for fut in as_completed(futures):
                res = fut.result()
                per_worker_results.append(res)
                rate = len(res["indexed_paths"]) / max(res["elapsed_sec"], 1e-6)
                print(
                    f"  Worker {res['worker_id']:02d} rendered: {len(res['indexed_paths'])} clips "
                    f"in {res['elapsed_sec']:.1f}s ({rate:.1f}/s)"
                )

        per_worker_results.sort(key=lambda r: r["worker_id"])
        pcm_chunks: list[np.ndarray] = []
        for res in per_worker_results:
            skipped_load += int(res["skipped_load"])
            skipped_invalid += int(res["skipped_invalid"])
            skipped_silent += int(res["skipped_silent"])
            if res["indexed_paths"]:
                indexed_paths.extend(res["indexed_paths"])
                indexed_midi_notes.extend(res["indexed_midi_notes"])
                pcm_chunks.append(res["pcm_audio"])

        if pcm_chunks:
            all_pcm = np.concatenate(pcm_chunks, axis=0)
            t_enc = time.perf_counter()
            model_desc = ast_model_id if embedder == "ast" else clap_model_id
            print(
                f"Encoding {all_pcm.shape[0]} clips with {enc_label} ('{model_desc}') "
                f"on '{resolved_device}' (batch_size={batch_sz})..."
            )
            emb_batches: list[np.ndarray] = []
            try:
                from tqdm import tqdm

                batch_starts: Any = tqdm(
                    range(0, all_pcm.shape[0], batch_sz),
                    desc=f"{enc_label} encoding",
                    unit="batch",
                )
            except ImportError:
                batch_starts = range(0, all_pcm.shape[0], batch_sz)

            for start in batch_starts:
                batch_audio = all_pcm[start : start + batch_sz].astype(np.float32) / 32767.0
                if embedder == "ast":
                    assert active_ast is not None
                    emb_batches.append(
                        active_ast.encode(
                            batch_audio,
                            sample_rate=cfg.audio_contract.sample_rate,
                            batch_size=batch_sz,
                        )
                    )
                else:
                    assert active_clap is not None
                    emb_batches.append(
                        active_clap.encode(
                            batch_audio, sample_rate=cfg.audio_contract.sample_rate
                        )
                    )
            embeddings_arr = np.concatenate(emb_batches, axis=0).astype(np.float32)
            enc_elapsed = time.perf_counter() - t_enc
            print(
                f"{enc_label} encoded {embeddings_arr.shape[0]} clips (dim={embeddings_arr.shape[1]}) "
                f"in {enc_elapsed:.1f}s ({embeddings_arr.shape[0] / max(enc_elapsed, 1e-6):.1f}/s)"
            )
        else:
            embeddings_arr = np.empty((0, 0), dtype=np.float32)

    # Parallel path for acoustic embedder (lightweight per-worker CPU encoding, zero extra RAM)
    elif embedder == "acoustic" and workers > 1 and host is None and len(presets) >= 2:
        num_workers = max(1, min(int(workers), len(presets)))
        print(
            f"Indexing {len(presets)} Serum 2 presets x {len(resolved_midi_notes)} pitch(es) "
            f"{resolved_midi_notes} across {num_workers} parallel workers "
            f"(embedder='acoustic')..."
        )
        ctx = multiprocessing.get_context("spawn")
        per_worker_results = []
        contract_dict = _contract_to_dict(cfg.audio_contract)
        with ProcessPoolExecutor(max_workers=num_workers, mp_context=ctx) as pool:
            futures = []
            for w_idx in range(num_workers):
                slice_paths = presets[w_idx::num_workers]
                payload = {
                    "embedder": "acoustic",
                    "worker_id": w_idx,
                    "preset_paths": [str(p) for p in slice_paths],
                    "audio_contract": contract_dict,
                    "midi_notes": resolved_midi_notes,
                    "vst_path": str(resolved_vst),
                    "plugin_name": resolved_plugin_name,
                    "backend": backend,
                    "min_rms": min_rms,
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
        embeddings_chunks = []
        for res in per_worker_results:
            skipped_load += int(res["skipped_load"])
            skipped_invalid += int(res["skipped_invalid"])
            skipped_silent += int(res["skipped_silent"])
            if res["indexed_paths"]:
                indexed_paths.extend(res["indexed_paths"])
                indexed_midi_notes.extend(res["indexed_midi_notes"])
                embeddings_chunks.append(res["embeddings"])

        embeddings_arr = (
            np.concatenate(embeddings_chunks, axis=0).astype(np.float32)
            if embeddings_chunks
            else np.empty((0, 0), dtype=np.float32)
        )

    # Parallel path for synth encoder when workers > 1 and no pre-constructed host/model was injected
    elif embedder == "synth" and workers > 1 and host is None and model is None and len(presets) >= 2:
        num_workers = max(1, min(int(workers), len(presets)))
        worker_device = "cpu" if device is None else device
        print(
            f"Indexing {len(presets)} Serum 2 presets x {len(resolved_midi_notes)} pitch(es) "
            f"{resolved_midi_notes} across {num_workers} parallel workers "
            f"(encoder device='{worker_device}')..."
        )
        ctx = multiprocessing.get_context("spawn")
        per_worker_results = []
        with ProcessPoolExecutor(max_workers=num_workers, mp_context=ctx) as pool:
            futures = []
            for w_idx in range(num_workers):
                # Round-robin slice balances heavy/light presets across workers
                slice_paths = presets[w_idx::num_workers]
                payload = {
                    "embedder": "synth",
                    "worker_id": w_idx,
                    "preset_paths": [str(p) for p in slice_paths],
                    "checkpoint_path": str(checkpoint_path),
                    "config_path": str(config_path) if config_path is not None else None,
                    "midi_notes": resolved_midi_notes,
                    "vst_path": str(resolved_vst),
                    "plugin_name": resolved_plugin_name,
                    "backend": backend,
                    "min_rms": min_rms,
                    "encode_batch_size": batch_sz,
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
        embeddings_chunks: list[np.ndarray] = []
        for res in per_worker_results:
            skipped_load += int(res["skipped_load"])
            skipped_invalid += int(res["skipped_invalid"])
            skipped_silent += int(res["skipped_silent"])
            if res["indexed_paths"]:
                indexed_paths.extend(res["indexed_paths"])
                indexed_midi_notes.extend(res["indexed_midi_notes"])
                embeddings_chunks.append(res["embeddings"])

        embeddings_arr = (
            np.concatenate(embeddings_chunks, axis=0).astype(np.float32)
            if embeddings_chunks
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

        def _encode_pending(audios: list[np.ndarray]) -> np.ndarray:
            if embedder == "acoustic":
                assert active_acoustic is not None
                return active_acoustic.encode(
                    audios, sample_rate=cfg.audio_contract.sample_rate
                )
            if embedder == "ast":
                assert active_ast is not None
                return active_ast.encode(
                    audios, sample_rate=cfg.audio_contract.sample_rate, batch_size=batch_sz
                )
            if embedder == "clap":
                assert active_clap is not None
                return active_clap.encode(
                    audios, sample_rate=cfg.audio_contract.sample_rate
                )
            assert loaded_model is not None
            embs = _encode_batch(loaded_model.encoder, audios, resolved_device)
            return np.stack(embs, axis=0).astype(np.float32)

        pending_paths: list[str] = []
        pending_notes: list[int] = []
        pending_audios: list[np.ndarray] = []
        emb_batches_seq: list[np.ndarray] = []

        for preset_path in iterator:
            try:
                loaded_ok = host.load_preset(preset_path)
            except Exception:
                loaded_ok = False
            if not loaded_ok:
                skipped_load += 1
                continue

            for note in resolved_midi_notes:
                audio = _render_note_at_midi(host, cfg.audio_contract, note)
                if not np.all(np.isfinite(audio)):
                    skipped_invalid += 1
                    continue

                rms = float(np.sqrt(np.mean(np.square(audio, dtype=np.float64))))
                if rms < min_rms:
                    skipped_silent += 1
                    continue

                audio, _ = peak_normalize(audio, target_peak=0.99)
                pending_paths.append(str(preset_path))
                pending_notes.append(int(note))
                pending_audios.append(np.asarray(audio, dtype=np.float32))

                if len(pending_audios) >= batch_sz:
                    emb_batches_seq.append(_encode_pending(pending_audios))
                    indexed_paths.extend(pending_paths)
                    indexed_midi_notes.extend(pending_notes)
                    pending_audios.clear()
                    pending_paths.clear()
                    pending_notes.clear()

        if pending_audios:
            emb_batches_seq.append(_encode_pending(pending_audios))
            indexed_paths.extend(pending_paths)
            indexed_midi_notes.extend(pending_notes)

        embeddings_arr = (
            np.concatenate(emb_batches_seq, axis=0).astype(np.float32)
            if emb_batches_seq
            else np.empty((0, 0), dtype=np.float32)
        )

    if len(indexed_paths) == 0:
        raise RuntimeError(
            f"Failed to index any presets from '{source_desc}' "
            f"(discovered={len(all_presets)}, skipped_load={skipped_load}, "
            f"skipped_silent={skipped_silent}, skipped_invalid={skipped_invalid})."
        )

    elapsed_total = time.perf_counter() - t_start
    unique_presets_count = len(set(indexed_paths))
    unique_count = int(len(np.unique(np.round(embeddings_arr, 4), axis=0)))
    print(
        f"Indexed {len(indexed_paths)} renders across {unique_presets_count} presets "
        f"(pitches={resolved_midi_notes}, {unique_count} unique embeddings) "
        f"in {elapsed_total:.1f}s ({unique_presets_count / max(elapsed_total, 1e-6):.1f} presets/s) | "
        f"skipped_load={skipped_load}, skipped_silent={skipped_silent}, skipped_invalid={skipped_invalid}"
    )

    metadata: dict[str, Any] = {
        "embedder": embedder,
        "checkpoint": str(checkpoint_path) if checkpoint_path is not None else None,
        "presets_dir": str(resolved_presets_dir),
        "instrument": cfg.instrument,
        "schema_version": cfg.schema_version,
        "sample_rate": cfg.audio_contract.sample_rate,
        "use_keyword_filter": use_keyword_filter if resolved_manifest is None else False,
        "midi_notes": resolved_midi_notes,
        "num_discovered": len(all_presets),
        "num_unique_presets": unique_presets_count,
        "num_indexed": len(indexed_paths),
        "unique_embeddings": unique_count,
        "skipped_load": skipped_load,
        "skipped_silent": skipped_silent,
        "skipped_invalid": skipped_invalid,
    }
    if resolved_manifest is not None:
        metadata["preset_manifest"] = str(resolved_manifest)
    if real_only:
        metadata["real_only"] = True
    if extra_dirs:
        metadata["extra_presets_dirs"] = [str(d) for d in extra_dirs]
    if embedder == "clap":
        metadata["clap_model_id"] = clap_model_id
    elif embedder == "ast":
        metadata["ast_model_id"] = ast_model_id
    elif embedder == "acoustic":
        from src.model.acoustic_encoder import ACOUSTIC_EMBEDDER_VERSION

        metadata["acoustic_version"] = ACOUSTIC_EMBEDDER_VERSION

    index = PresetIndex(
        preset_paths=indexed_paths,
        embeddings=embeddings_arr,
        metadata=metadata,
        midi_notes=indexed_midi_notes if (len(resolved_midi_notes) > 1 or midi_notes is not None) else None,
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
        default=None,
        help="Path to trained InverseSynthModel `.pt` checkpoint (required for --embedder synth).",
    )
    parser.add_argument(
        "--embedder",
        choices=["ast", "acoustic", "clap", "synth"],
        default="ast",
        help="Audio embedding backend: 'ast' (default, Audio Spectrogram Transformer), 'acoustic' (spectral+envelope), 'clap' (LAION-CLAP), or 'synth' (InverseSynthModel).",
    )
    parser.add_argument(
        "--ast-model",
        type=str,
        default=DEFAULT_AST_MODEL_ID,
        help=f"HuggingFace AST model ID when --embedder ast is used (default: {DEFAULT_AST_MODEL_ID}).",
    )
    parser.add_argument(
        "--clap-model",
        type=str,
        default=DEFAULT_CLAP_MODEL_ID,
        help=f"HuggingFace CLAP model ID when --embedder clap is used (default: {DEFAULT_CLAP_MODEL_ID}).",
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
        "--extra-presets-dir",
        action="append",
        type=Path,
        default=None,
        help="Additional preset directory to scan recursively (may be repeated).",
    )
    parser.add_argument(
        "--preset-manifest",
        type=Path,
        default=None,
        help="Optional JSON catalog/manifest file (e.g. data/expanded_presets/catalog.json) listing presets to index.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional explicit parameter schema JSON (defaults to checkpoint config_dict or configs/bass_v1.json).",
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
        default=8,
        help="Batch size for audio encoder inference (default: 8).",
    )
    parser.add_argument(
        "--midi-notes",
        type=str,
        default=None,
        help="Comma-separated MIDI notes to render per preset (defaults to '36' for ast/clap/synth, '28,32,36' for acoustic).",
    )
    parser.add_argument(
        "--real-only",
        action="store_true",
        help="Index only real human-designed bass presets (excludes HYB_* hybrids and non-bass synth distractors).",
    )
    args = parser.parse_args(argv)

    if args.embedder == "synth" and args.checkpoint is None:
        parser.error("--checkpoint is required when --embedder synth is selected.")

    resolved_cli_midi = (
        args.midi_notes
        if args.midi_notes is not None
        else ("28,32,36" if args.embedder == "acoustic" else "36")
    )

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
        embedder=args.embedder,
        clap_model_id=args.clap_model,
        ast_model_id=args.ast_model,
        extra_presets_dirs=args.extra_presets_dir,
        preset_manifest=args.preset_manifest,
        midi_notes=resolved_cli_midi,
        real_only=args.real_only,
    )
    print(
        f"Saved PresetIndex with {len(index)} rows "
        f"({index.metadata.get('num_unique_presets', len(index))} unique presets, "
        f"pitches={index.metadata.get('midi_notes')}, embedder={args.embedder}, "
        f"dim={index.embeddings.shape[1]}) to: {args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
