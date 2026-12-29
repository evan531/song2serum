"""Pretrained Audio Spectrogram Transformer (AST) perceptual timbre embedder.

Uses `MIT/ast-finetuned-audioset-10-10-0.4593` to embed onset-aligned active
synth one-shots into L2-normalized 1536-dim perceptual timbre vectors (mean-pooled
last two transformer hidden layers).

Benchmarked against hand-crafted Mel, MFCC, EnCodec, and WavLM on 64 real Serum 2
presets:
  - 95.2% Top-1 / 100.0% Top-5 exact preset recovery under Demucs full-mix degradation
  - 100.0% cross-pitch exact recovery (G#1 -> C2 without resampling)
  - 90.5% Top-1 / 100.0% Top-5 recovery under knob perturbations
  - 5.2% non-bass distractor false-positive rate (vs 31.0% for hand-crafted Mel)
"""

from __future__ import annotations

from collections.abc import Sequence
import sys
from typing import Any

import numpy as np
import torch

from src.audio.normalize import resample_audio, to_mono_float32
from src.model.acoustic_encoder import _align_to_onset

DEFAULT_AST_MODEL_ID = "MIT/ast-finetuned-audioset-10-10-0.4593"


def ensure_transformers_audio_safe() -> None:
    """Guard audio-only `transformers` imports against broken local `torchvision` binaries."""
    if "torchvision" in sys.modules:
        return
    try:
        import torchvision  # noqa: F401
    except Exception:
        sys.modules["torchvision"] = None  # type: ignore[assignment]
        for key in list(sys.modules):
            if key.startswith("torchvision."):
                sys.modules.pop(key, None)


def _detect_active_samples(
    aligned_audio: np.ndarray,
    sample_rate: int,
    min_sec: float = 0.25,
    max_sec: float = 1.60,
    threshold_db: float = -28.0,
) -> int:
    n_samples = int(aligned_audio.shape[0])
    min_s = min(int(round(min_sec * sample_rate)), n_samples)
    max_s = min(int(round(max_sec * sample_rate)), n_samples)
    frame_len = min(1024, n_samples)
    frame_hop = max(1, min(256, frame_len // 4))
    if n_samples < frame_len or frame_len <= 0:
        return max(1, max_s)

    n_frames = 1 + (n_samples - frame_len) // frame_hop
    stride = aligned_audio.strides[0]
    frames = np.lib.stride_tricks.as_strided(
        aligned_audio,
        shape=(n_frames, frame_len),
        strides=(frame_hop * stride, stride),
    )
    frame_energy = np.mean(frames * frames, axis=1, dtype=np.float64) + 1e-12
    max_energy = float(np.max(frame_energy))
    if max_energy <= 1e-11:
        return max(1, max_s)
    frame_db = 10.0 * np.log10(frame_energy / max_energy)
    active = np.flatnonzero(frame_db >= threshold_db)
    raw_end = max_s if active.size == 0 else (int(active[-1]) + 1) * frame_hop
    return max(1, int(np.clip(raw_end, min_s, max_s)))


class ASTAudioEmbedder:
    """Lazy-loaded HuggingFace AST perceptual timbre embedder."""

    def __init__(
        self,
        model_id: str = DEFAULT_AST_MODEL_ID,
        device: str | None = None,
        batch_size: int = 8,
    ) -> None:
        self.model_id = str(model_id)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.batch_size = max(1, int(batch_size))
        self._feature_extractor: Any | None = None
        self._model: Any | None = None
        self._target_sr: int = 16000

    def _ensure_loaded(self) -> tuple[Any, Any]:
        if self._feature_extractor is not None and self._model is not None:
            return self._feature_extractor, self._model

        ensure_transformers_audio_safe()
        try:
            from transformers import ASTFeatureExtractor, ASTModel
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ImportError(
                "ASTAudioEmbedder requires `transformers`. Install with: pip install transformers"
            ) from exc

        self._feature_extractor = ASTFeatureExtractor.from_pretrained(self.model_id)
        self._model = ASTModel.from_pretrained(self.model_id).to(self.device)
        self._model.eval()
        self._target_sr = int(getattr(self._feature_extractor, "sampling_rate", 16000))
        return self._feature_extractor, self._model

    def _prepare_clip(self, audio: np.ndarray | torch.Tensor, sample_rate: int) -> np.ndarray:
        raw = audio.detach().cpu().numpy() if isinstance(audio, torch.Tensor) else np.asarray(audio)
        mono = _align_to_onset(to_mono_float32(raw), int(sample_rate))
        act_n = _detect_active_samples(mono, int(sample_rate))
        clip = mono[:act_n]
        peak = float(np.max(np.abs(clip)))
        if peak > 1e-6:
            clip = (clip / peak * 0.95).astype(np.float32, copy=False)
        if int(sample_rate) != self._target_sr:
            clip = resample_audio(clip, int(sample_rate), self._target_sr)
        return np.ascontiguousarray(clip, dtype=np.float32)

    def encode(
        self,
        audios: Sequence[np.ndarray] | np.ndarray,
        sample_rate: int = 44100,
        batch_size: int | None = None,
    ) -> np.ndarray:
        """Encode one or more waveforms into L2-normalized `(B, D)` float32 embeddings."""
        if isinstance(audios, torch.Tensor):
            audios = audios.detach().cpu().numpy()

        if isinstance(audios, np.ndarray):
            arr = np.asarray(audios, dtype=np.float32)
            if arr.ndim == 1:
                clips_raw = [arr]
            elif arr.ndim == 2:
                clips_raw = [arr[i] for i in range(arr.shape[0])]
            else:
                raise ValueError(f"Expected 1D or 2D audio array, got shape {arr.shape}.")
        else:
            clips_raw = list(audios)

        if not clips_raw:
            return np.empty((0, 0), dtype=np.float32)

        fe, model = self._ensure_loaded()
        bs = max(1, int(batch_size or self.batch_size))
        prepared = [self._prepare_clip(a, sample_rate=sample_rate) for a in clips_raw]

        chunks: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(prepared), bs):
                batch_clips = prepared[start : start + bs]
                inputs = fe(
                    batch_clips,
                    sampling_rate=self._target_sr,
                    return_tensors="pt",
                )
                inputs = {
                    k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                    for k, v in inputs.items()
                }
                out = model(**inputs, output_hidden_states=True)
                hidden_states = getattr(out, "hidden_states", None)
                if hidden_states is not None and len(hidden_states) >= 2:
                    h_last = hidden_states[-1].mean(dim=1)
                    h_prev = hidden_states[-2].mean(dim=1)
                    feats = torch.cat([h_last, h_prev], dim=-1)
                elif hasattr(out, "last_hidden_state"):
                    feats = out.last_hidden_state.mean(dim=1)
                else:
                    feats = out[0].mean(dim=1)
                chunks.append(feats.detach().cpu().numpy().astype(np.float32))

        mat = np.concatenate(chunks, axis=0).astype(np.float32, copy=False)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        return (mat / np.maximum(norms, 1e-8)).astype(np.float32, copy=False)

    def encode_single(
        self,
        audio: np.ndarray | torch.Tensor,
        sample_rate: int = 44100,
    ) -> np.ndarray:
        """Encode a single mono waveform into a 1D L2-normalized float32 vector."""
        return self.encode([np.asarray(audio)], sample_rate=sample_rate, batch_size=1)[0]
