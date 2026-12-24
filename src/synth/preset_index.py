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
import json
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
    host: SerumHost | None = None,
    model: Any | None = None,
    config: SynthConfig | None = None,
) -> PresetIndex:
    """Render seed presets through Serum 2, encode them, and save a `PresetIndex`."""
    from src.pipeline import load_inverse_synth_checkpoint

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
    presets = discover_presets(resolved_presets_dir, keywords=keywords)
    if max_presets is not None and max_presets > 0:
        presets = presets[: int(max_presets)]

    if not presets:
        raise FileNotFoundError(
            f"No presets found in '{resolved_presets_dir}' "
            f"(keyword_filter={use_keyword_filter})."
        )

    if host is None:
        resolved_vst = Path(vst_path) if vst_path is not None else env.serum_vst_path
        resolved_plugin_name = plugin_name if plugin_name is not None else env.serum_plugin_name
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

    indexed_paths: list[str] = []
    embeddings_list: list[np.ndarray] = []
    skipped_load = 0
    skipped_invalid = 0
    skipped_silent = 0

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
        audio_tensor = (
            torch.from_numpy(np.asarray(audio, dtype=np.float32))
            .unsqueeze(0)
            .to(resolved_device)
        )
        with torch.no_grad():
            emb = loaded_model.encoder(audio_tensor)

        emb_vec = emb[0].detach().cpu().numpy().astype(np.float32)
        emb_vec = emb_vec / max(float(np.linalg.norm(emb_vec)), 1e-8)

        indexed_paths.append(str(preset_path))
        embeddings_list.append(emb_vec)

    if not embeddings_list:
        raise RuntimeError(
            f"Failed to index any presets from '{resolved_presets_dir}' "
            f"(discovered={len(presets)}, skipped_load={skipped_load}, "
            f"skipped_silent={skipped_silent}, skipped_invalid={skipped_invalid})."
        )

    embeddings_arr = np.stack(embeddings_list, axis=0).astype(np.float32)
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
            "num_discovered": len(presets),
            "num_indexed": len(indexed_paths),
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
    )
    print(
        f"Saved PresetIndex with {len(index)} presets "
        f"(dim={index.embeddings.shape[1]}) to: {args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
