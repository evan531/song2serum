"""Sharded WebDataset-compatible `.tar` dataset loader for Serum 2 audio + labels."""

from __future__ import annotations

import json
import random
import tarfile
from collections import OrderedDict
from pathlib import Path
from typing import Any, BinaryIO, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from src.config import SynthConfig


def _decode_flac(data: bytes) -> tuple[np.ndarray, int]:
    """Decode FLAC bytes via `src.synth.dataset_gen.decode_flac_bytes`."""
    from src.synth.dataset_gen import decode_flac_bytes

    return decode_flac_bytes(data)


def split_shards(
    shards_dir: Path | str,
    val_fraction: float = 0.1,
    seed: int = 42,
) -> tuple[list[Path], list[Path]]:
    """Split `.tar` shards in `shards_dir` into deterministic train and validation lists.

    Args:
        shards_dir: Directory containing `.tar` shard files.
        val_fraction: Fraction of shards to allocate to validation in `[0.0, 1.0)`.
        seed: Random seed for deterministic shard shuffling.

    Returns:
        `(train_shards, val_shards)` lists of `Path` objects.
    """
    directory = Path(shards_dir)
    if not directory.exists():
        raise FileNotFoundError(f"Shards directory does not exist: {directory}")

    shards = sorted(directory.glob("*.tar"))
    if not shards:
        raise FileNotFoundError(f"No .tar shards found in: {directory}")

    if not (0.0 <= val_fraction < 1.0):
        raise ValueError(f"val_fraction must be in [0.0, 1.0), got {val_fraction}")

    shuffled = list(shards)
    rng = random.Random(seed)
    rng.shuffle(shuffled)

    if val_fraction == 0.0 or len(shuffled) < 2:
        return shuffled, []

    num_val = max(1, int(round(len(shuffled) * val_fraction)))
    num_val = min(num_val, len(shuffled) - 1)
    val_shards = sorted(shuffled[:num_val])
    train_shards = sorted(shuffled[num_val:])
    return train_shards, val_shards


class ShardedSerumDataset(Dataset[dict[str, Any]]):
    """PyTorch Dataset that lazily reads `{sample_id}.flac` + `{sample_id}.json` from `.tar` shards.

    Safe across Windows (`spawn`) and Linux (`fork`) `DataLoader` workers: tar handles are
    never serialized across processes and are opened lazily per worker with a bounded LRU cache.
    """

    def __init__(
        self,
        shard_paths: Sequence[Path | str] | Path | str,
        config: SynthConfig,
        max_open_shards: int = 32,
    ) -> None:
        self.config = config
        self.max_open_shards = max(1, int(max_open_shards))
        self.shard_paths = self._normalize_shard_paths(shard_paths)
        # (shard_path, flac_offset, flac_size, json_offset, json_size)
        self._index: list[tuple[Path, int, int, int, int]] = []
        self._file_cache: OrderedDict[Path, BinaryIO] = OrderedDict()

        self._build_index()

    @staticmethod
    def _normalize_shard_paths(
        shard_paths: Sequence[Path | str] | Path | str,
    ) -> list[Path]:
        if isinstance(shard_paths, (Path, str)):
            p = Path(shard_paths)
            if p.is_dir():
                paths = sorted(p.glob("*.tar"))
                if not paths:
                    raise FileNotFoundError(f"No .tar shards found in: {p}")
                return paths
            return [p]
        paths = [Path(p) for p in shard_paths]
        if not paths:
            raise ValueError("shard_paths must contain at least one .tar shard.")
        return paths

    def _build_index(self) -> None:
        for shard_path in self.shard_paths:
            if not shard_path.exists():
                raise FileNotFoundError(f"Shard file not found: {shard_path}")

            flacs: dict[str, tuple[int, int]] = {}
            jsons: dict[str, tuple[int, int]] = {}
            order: list[str] = []

            with tarfile.open(shard_path, mode="r") as tar:
                for member in tar.getmembers():
                    if not member.isfile():
                        continue
                    name = member.name
                    span = (int(member.offset_data), int(member.size))
                    if name.endswith(".flac"):
                        sample_id = name[:-5]
                        flacs[sample_id] = span
                        if sample_id not in jsons:
                            order.append(sample_id)
                    elif name.endswith(".json"):
                        sample_id = name[:-5]
                        jsons[sample_id] = span
                        if sample_id not in flacs:
                            order.append(sample_id)

            for sample_id in order:
                if sample_id in flacs and sample_id in jsons:
                    f_off, f_size = flacs[sample_id]
                    j_off, j_size = jsons[sample_id]
                    self._index.append((shard_path, f_off, f_size, j_off, j_size))

    def _get_file(self, shard_path: Path) -> BinaryIO:
        fh = self._file_cache.get(shard_path)
        if fh is not None:
            self._file_cache.move_to_end(shard_path)
            return fh

        if len(self._file_cache) >= self.max_open_shards:
            _, oldest = self._file_cache.popitem(last=False)
            oldest.close()

        fh = open(shard_path, "rb")
        self._file_cache[shard_path] = fh
        return fh

    def close(self) -> None:
        while self._file_cache:
            _, fh = self._file_cache.popitem(last=False)
            try:
                fh.close()
            except Exception:
                pass

    def __getstate__(self) -> dict[str, Any]:
        # Do not pickle open file handles across DataLoader worker processes
        state = self.__dict__.copy()
        state["_file_cache"] = OrderedDict()
        return state

    def __del__(self) -> None:
        self.close()

    def __len__(self) -> int:
        return len(self._index)

    def _enforce_audio_length(self, audio: np.ndarray) -> np.ndarray:
        if audio.ndim > 1:
            audio = audio.mean(axis=-1)
        audio = np.asarray(audio, dtype=np.float32)

        target_len = self.config.audio_contract.num_samples
        if len(audio) > target_len:
            audio = audio[:target_len]
        elif len(audio) < target_len:
            pad = np.zeros(target_len - len(audio), dtype=np.float32)
            audio = np.concatenate([audio, pad], axis=0)
        return audio

    def _extract_continuous(self, meta: dict[str, Any]) -> torch.Tensor:
        cont_specs = self.config.continuous_params
        if not cont_specs:
            return torch.empty(0, dtype=torch.float32)

        params_map = meta.get("params")
        if isinstance(params_map, dict) and all(spec.name in params_map for spec in cont_specs):
            values = [float(params_map[spec.name]) for spec in cont_specs]
        else:
            raw_cont = meta.get("continuous")
            if raw_cont is None or len(raw_cont) != len(cont_specs):
                raise ValueError(
                    f"Continuous targets mismatch in sample '{meta.get('sample_id')}': "
                    f"expected {len(cont_specs)}, got {0 if raw_cont is None else len(raw_cont)}"
                )
            values = [float(v) for v in raw_cont]

        return torch.tensor(values, dtype=torch.float32)

    def _extract_categorical(self, meta: dict[str, Any]) -> dict[str, torch.Tensor]:
        cat_map = meta.get("categorical", {})
        params_map = meta.get("params", {})
        result: dict[str, torch.Tensor] = {}

        for spec in self.config.categorical_params:
            if isinstance(cat_map, dict) and spec.name in cat_map:
                cls_idx = int(cat_map[spec.name])
            elif isinstance(params_map, dict) and spec.name in params_map:
                cls_idx = spec.normalized_to_class(float(params_map[spec.name]))
            else:
                raise KeyError(
                    f"Missing categorical target '{spec.name}' in sample '{meta.get('sample_id')}'."
                )
            result[spec.name] = torch.tensor(cls_idx, dtype=torch.long)

        return result

    def __getitem__(self, idx: int) -> dict[str, Any]:
        shard_path, flac_off, flac_size, json_off, json_size = self._index[idx]
        fh = self._get_file(shard_path)

        fh.seek(flac_off)
        flac_bytes = fh.read(flac_size)
        fh.seek(json_off)
        json_bytes = fh.read(json_size)

        audio_np, _sr = _decode_flac(flac_bytes)
        audio_np = self._enforce_audio_length(audio_np)
        audio_tensor = torch.from_numpy(audio_np.copy()).to(dtype=torch.float32)

        meta: dict[str, Any] = json.loads(json_bytes.decode("utf-8"))
        sample_id = str(meta.get("sample_id", f"{shard_path.stem}_{idx:06d}"))

        return {
            "audio": audio_tensor,
            "continuous": self._extract_continuous(meta),
            "categorical": self._extract_categorical(meta),
            "sample_id": sample_id,
        }
