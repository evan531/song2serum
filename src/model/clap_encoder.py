"""Pretrained CLAP audio encoder for timbre/FX-aware Serum 2 preset retrieval.

Lazily loads HuggingFace `transformers.ClapModel` and `ClapProcessor` on first
inference call so importing this module is instantaneous and offline-safe.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import torch

from src.audio.normalize import resample_audio, to_mono_float32

DEFAULT_CLAP_MODEL_ID = "laion/larger_clap_music"
CLAP_SAMPLE_RATE = 48000


def _import_clap_classes() -> tuple[type[Any], type[Any]]:
    """Lazily import `ClapModel` and `ClapProcessor` from `transformers`."""
    try:
        from transformers import ClapModel, ClapProcessor

        return ClapModel, ClapProcessor
    except ImportError as exc:
        # Handle broken/mismatched local torchvision builds (e.g.
        # `RuntimeError: operator torchvision::nms does not exist`) that cause
        # `transformers.image_utils` to fail even though CLAP is audio-only.
        cause_text = f"{exc} {exc.__cause__!r}"
        if "torchvision" in cause_text:
            import transformers.utils.import_utils as tf_import_utils

            tf_import_utils._torchvision_available = False  # type: ignore[attr-defined]
            from transformers import ClapModel, ClapProcessor

            return ClapModel, ClapProcessor
        raise ImportError(
            "HuggingFace `transformers` is required for ClapAudioEmbedder. "
            "Install with: pip install transformers"
        ) from exc
    except RuntimeError as exc:
        if "torchvision" not in str(exc):
            raise
        import transformers.utils.import_utils as tf_import_utils

        tf_import_utils._torchvision_available = False  # type: ignore[attr-defined]
        from transformers import ClapModel, ClapProcessor

        return ClapModel, ClapProcessor


def _extract_feature_tensor(output: Any) -> torch.Tensor:
    """Extract a 2D feature tensor from raw Tensor or HF model output objects."""
    if isinstance(output, torch.Tensor):
        return output
    pooler = getattr(output, "pooler_output", None)
    if isinstance(pooler, torch.Tensor):
        return pooler
    audio_embeds = getattr(output, "audio_embeds", None)
    if isinstance(audio_embeds, torch.Tensor):
        return audio_embeds
    last_hidden = getattr(output, "last_hidden_state", None)
    if isinstance(last_hidden, torch.Tensor):
        return last_hidden.mean(dim=1) if last_hidden.ndim >= 3 else last_hidden
    if isinstance(output, (tuple, list)) and output and isinstance(output[0], torch.Tensor):
        return output[0]
    raise TypeError(
        f"Unsupported output type from CLAP model.get_audio_features(): {type(output)!r}"
    )


def _normalize_audio_batch(
    audios: Sequence[np.ndarray] | np.ndarray,
) -> list[np.ndarray]:
    """Normalize a 1D clip, 2D batch array, or sequence of 1D arrays into a list of 1D float32 arrays."""
    if isinstance(audios, torch.Tensor):
        audios = audios.detach().cpu().numpy()

    if isinstance(audios, np.ndarray):
        arr = np.asarray(audios, dtype=np.float32)
        if arr.ndim == 1:
            return [arr]
        if arr.ndim == 2:
            return [np.asarray(arr[i], dtype=np.float32) for i in range(arr.shape[0])]
        raise ValueError(
            f"Expected a 1D waveform or 2D (B, T) batch array, got shape {arr.shape}."
        )

    clips: list[np.ndarray] = []
    for item in audios:
        if isinstance(item, torch.Tensor):
            item_arr = item.detach().cpu().numpy()
        else:
            item_arr = np.asarray(item)
        mono = to_mono_float32(item_arr)
        clips.append(np.asarray(mono, dtype=np.float32))
    return clips


def _l2_normalize_rows(matrix: np.ndarray) -> np.ndarray:
    arr = np.asarray(matrix, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[np.newaxis, :]
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D embeddings of shape (B, D), got shape {arr.shape}.")
    if arr.shape[0] == 0:
        return arr
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return (arr / np.maximum(norms, 1e-8)).astype(np.float32, copy=False)


class ClapAudioEmbedder:
    """Lazy wrapper around HuggingFace LAION-CLAP for L2-normalized audio embeddings."""

    def __init__(
        self,
        model_id: str = DEFAULT_CLAP_MODEL_ID,
        device: str | None = None,
    ) -> None:
        self.model_id: str = str(model_id)
        self.device: str = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.target_sample_rate: int = CLAP_SAMPLE_RATE
        self._model: Any = None
        self._processor: Any = None

    def _ensure_loaded(self) -> None:
        if self._model is not None and self._processor is not None:
            return

        ClapModel, ClapProcessor = _import_clap_classes()
        if self._processor is None:
            self._processor = ClapProcessor.from_pretrained(self.model_id)
        if self._model is None:
            model = ClapModel.from_pretrained(self.model_id)
            model.to(self.device)
            model.eval()
            self._model = model

    def encode(
        self,
        audios: Sequence[np.ndarray] | np.ndarray,
        sample_rate: int = 44100,
    ) -> np.ndarray:
        """Encode one or more mono waveforms into L2-normalized `(B, D)` float32 embeddings.

        Args:
            audios: Either a single 1D float32 array, a 2D `(B, T)` array, or a
                sequence of 1D float32 arrays.
            sample_rate: Input sample rate in Hz (default: 44100). Each clip is
                resampled to CLAP's native 48,000 Hz before feature extraction.

        Returns:
            `np.ndarray` of dtype `np.float32` and shape `(B, D)` with unit L2 norm rows.
        """
        clips = _normalize_audio_batch(audios)
        if not clips:
            return np.empty((0, 0), dtype=np.float32)

        self._ensure_loaded()

        sr = int(sample_rate)
        resampled = [
            np.asarray(resample_audio(clip, sr, self.target_sample_rate), dtype=np.float32)
            for clip in clips
        ]

        try:
            raw_inputs = self._processor(
                audios=resampled,
                sampling_rate=self.target_sample_rate,
                return_tensors="pt",
            )
        except TypeError:
            # Compatibility with transformers >= 4.59 / 5.x where `audios` was renamed to `audio`
            raw_inputs = self._processor(
                audio=resampled,
                sampling_rate=self.target_sample_rate,
                return_tensors="pt",
            )

        inputs = {
            k: (v.to(self.device) if isinstance(v, torch.Tensor) else v)
            for k, v in raw_inputs.items()
        }

        with torch.no_grad():
            raw_features = self._model.get_audio_features(**inputs)

        features = _extract_feature_tensor(raw_features)
        embeddings = features.detach().cpu().numpy().astype(np.float32)
        return _l2_normalize_rows(embeddings)
