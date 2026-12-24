"""Direct acoustic timbre & envelope embedder for bass preset retrieval.

Computes an onset-aligned, perceptually balanced acoustic descriptor directly
from mono 44.1 kHz one-shots (zero neural downloads, ~2 ms/clip on CPU):
  - Multi-region Log-Mel dB profile (attack / body mean / body modulation std / tail)
  - Temporal RMS loudness envelope (distinguishes plucks, decays, sustains, wobbles)
  - 4-band spectral energy balance (sub / low-mid / growl-mid / high-fizz)
  - Spectral brightness & flux summary

Unlike genre-level embeddings (e.g. CLAP trained on 10s full songs), this
directly separates fine-grained synth bass timbres, filter brightness, sub
weight, envelope shape, and LFO movement.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch

from src.audio.normalize import pad_or_trim, resample_audio, to_mono_float32
from src.model.encoder import build_mel_filterbank


def _align_to_onset(audio: np.ndarray, sample_rate: int, threshold_db: float = -35.0) -> np.ndarray:
    """Shift leading near-silence to t=0 so input slices align with Serum's t=0 MIDI onset."""
    peak = float(np.max(np.abs(audio)))
    if peak < 1e-6:
        return audio
    thresh = peak * (10.0 ** (threshold_db / 20.0))
    above = np.flatnonzero(np.abs(audio) >= thresh)
    if above.size == 0:
        return audio
    # Back up slightly (3 ms) to preserve transient attack ramp
    pre_samples = int(0.003 * sample_rate)
    onset = max(0, int(above[0]) - pre_samples)
    if onset == 0:
        return audio
    return pad_or_trim(audio[onset:], len(audio))


def _block_normalize(vec: np.ndarray, weight: float) -> np.ndarray:
    """Center/normalize a feature block to controlled L2 weight so no single block dominates."""
    v = np.asarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(v))
    if norm < 1e-8:
        return np.zeros_like(v, dtype=np.float32)
    return (v / norm) * float(weight)


class AcousticAudioEmbedder:
    """Fast perceptual spectral + temporal envelope embedder for synth one-shots."""

    def __init__(
        self,
        sample_rate: int = 44100,
        duration_sec: float = 2.0,
        n_fft: int = 2048,
        hop_length: int = 512,
        n_mels: int = 64,
        n_env_bins: int = 32,
    ) -> None:
        self.sample_rate = int(sample_rate)
        self.num_samples = int(round(sample_rate * duration_sec))
        self.n_fft = int(n_fft)
        self.hop_length = int(hop_length)
        self.n_mels = int(n_mels)
        self.n_env_bins = int(n_env_bins)

        self._window = torch.hann_window(self.n_fft, dtype=torch.float32)
        self._mel_basis = build_mel_filterbank(
            sample_rate=self.sample_rate,
            n_fft=self.n_fft,
            n_mels=self.n_mels,
            f_min=25.0,
            f_max=min(16000.0, self.sample_rate / 2.0),
        )
        self._freqs = np.linspace(0.0, self.sample_rate / 2.0, self.n_fft // 2 + 1, dtype=np.float32)
        self._band_masks = [
            (self._freqs >= 25.0) & (self._freqs < 120.0),     # sub
            (self._freqs >= 120.0) & (self._freqs < 500.0),    # low-mid
            (self._freqs >= 500.0) & (self._freqs < 2500.0),   # growl / formant mid
            (self._freqs >= 2500.0) & (self._freqs <= 16000.0),  # presence / fizz
        ]

    def _encode_single(self, audio: np.ndarray, sample_rate: int) -> np.ndarray:
        mono = to_mono_float32(audio)
        if int(sample_rate) != self.sample_rate:
            mono = resample_audio(mono, int(sample_rate), self.sample_rate)
        mono = pad_or_trim(mono, self.num_samples)
        mono = _align_to_onset(mono, self.sample_rate)

        peak = float(np.max(np.abs(mono)))
        if peak > 1e-7:
            mono = (mono / peak).astype(np.float32)

        wav_t = torch.from_numpy(mono).unsqueeze(0)
        stft = torch.stft(
            wav_t,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.n_fft,
            window=self._window,
            center=True,
            return_complex=True,
        )
        power = (stft.real.pow(2) + stft.imag.pow(2))[0]  # (n_freqs, T)
        mel = torch.matmul(self._mel_basis, power).numpy()  # (n_mels, T)
        power_np = power.numpy()
        n_frames = mel.shape[1]

        # Identify active (audible) frames (> -25 dB relative to loudest frame) so a short
        # 0.4s single bass hit from a song matches a 1.4s sustained Serum preset on pure timbre!
        frame_energy = np.sum(power_np, axis=0) + 1e-12
        frame_db = 10.0 * np.log10(frame_energy / (float(np.max(frame_energy)) + 1e-12))
        active = np.flatnonzero(frame_db >= -25.0)
        if active.size < 4:
            active = np.arange(n_frames)

        # Relative dB in [-60, 0] -> normalized [-1, +1] computed over active frames
        active_mel = mel[:, active]
        mel_max = float(np.max(active_mel)) + 1e-10
        mel_db = 10.0 * np.log10(np.maximum(active_mel / mel_max, 1e-6))
        mel_norm = (mel_db + 30.0) / 30.0  # [-1.0, +1.0]

        n_act = mel_norm.shape[1]
        k_atk = max(2, min(n_act, int(round(0.25 * n_act))))
        atk_mel = mel_norm[:, :k_atk].mean(axis=1)
        body_mel_mean = mel_norm.mean(axis=1)
        body_mel_std = mel_norm.std(axis=1)
        # Upper-half active spectral shape (captures formant/filter movement across the hit)
        late_mel = mel_norm[:, max(0, n_act // 2) :].mean(axis=1)

        # Duration-normalized internal amplitude shape (16 bins stretched across the active hit)
        act_start = max(0, int(active[0]) * self.hop_length)
        act_end = min(self.num_samples, (int(active[-1]) + 1) * self.hop_length)
        act_audio = mono[act_start:act_end] if act_end > act_start + 16 else mono
        n_shape_bins = 16
        bin_edges = np.linspace(0, len(act_audio), n_shape_bins + 1, dtype=int)
        env = np.empty(n_shape_bins, dtype=np.float32)
        for i in range(n_shape_bins):
            seg = act_audio[bin_edges[i] : max(bin_edges[i] + 1, bin_edges[i + 1])]
            env[i] = float(np.sqrt(np.mean(seg * seg) + 1e-10))
        env_max = float(np.max(env)) + 1e-10
        env_db = 20.0 * np.log10(np.maximum(env / env_max, 1e-3))
        env_norm = (env_db + 30.0) / 30.0

        # 4-band spectral energy balance strictly over active frames
        active_power = power_np[:, active]
        total_energy = float(np.sum(active_power)) + 1e-10
        band_feats = np.array(
            [
                np.log10(float(np.sum(active_power[mask])) / total_energy + 1e-5)
                for mask in self._band_masks
            ],
            dtype=np.float32,
        )
        band_feats = (band_feats + 2.0) / 2.0

        # Spectral flux (modulation/wobble inside active frames) + brightness centroid
        mel_diff = np.diff(mel_norm, axis=1) if n_act > 1 else np.zeros((self.n_mels, 1), dtype=np.float32)
        flux_mean = float(np.mean(np.abs(mel_diff)))
        flux_std = float(np.std(np.abs(mel_diff)))
        spec_mag = np.sqrt(active_power + 1e-12)
        mag_sum = np.sum(spec_mag, axis=0) + 1e-10
        centroid_hz = np.sum(self._freqs[:, None] * spec_mag, axis=0) / mag_sum
        centroid_log = (np.log2(np.clip(centroid_hz, 30.0, 16000.0)) - 8.0) / 4.0
        dynamics_feats = np.array(
            [
                float(np.mean(centroid_log)),
                float(np.std(centroid_log)),
                flux_mean * 4.0 - 0.5,
                flux_std * 4.0 - 0.5,
            ],
            dtype=np.float32,
        )

        # Timbre & spectral bands dominate (~85%); internal envelope shape is a gentle tie-breaker
        combined = np.concatenate(
            [
                _block_normalize(atk_mel, weight=1.1),
                _block_normalize(body_mel_mean, weight=1.8),
                _block_normalize(body_mel_std, weight=1.0),
                _block_normalize(late_mel, weight=0.9),
                _block_normalize(env_norm, weight=0.5),
                _block_normalize(band_feats, weight=1.6),
                _block_normalize(dynamics_feats, weight=0.9),
            ],
            axis=0,
        ).astype(np.float32)

        norm = float(np.linalg.norm(combined))
        return combined / max(norm, 1e-8)

    def encode(
        self,
        audios: Sequence[np.ndarray] | np.ndarray,
        sample_rate: int = 44100,
    ) -> np.ndarray:
        """Encode one or more waveforms into L2-normalized `(B, D)` float32 embeddings."""
        if isinstance(audios, torch.Tensor):
            audios = audios.detach().cpu().numpy()

        if isinstance(audios, np.ndarray):
            arr = np.asarray(audios, dtype=np.float32)
            if arr.ndim == 1:
                clips = [arr]
            elif arr.ndim == 2:
                clips = [arr[i] for i in range(arr.shape[0])]
            else:
                raise ValueError(f"Expected 1D or 2D audio array, got shape {arr.shape}.")
        else:
            clips = [
                a.detach().cpu().numpy() if isinstance(a, torch.Tensor) else np.asarray(a)
                for a in audios
            ]

        if not clips:
            return np.empty((0, 0), dtype=np.float32)

        rows = [self._encode_single(clip, sample_rate=sample_rate) for clip in clips]
        return np.stack(rows, axis=0).astype(np.float32)
