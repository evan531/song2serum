"""Direct acoustic timbre, growl-band, & modulation embedder for bass preset retrieval.

Computes an onset-aligned, perceptually balanced acoustic descriptor directly
from mono 44.1 kHz one-shots (zero neural downloads, ~3 ms/clip on CPU):
  - Full-band Log-Mel dB profile (attack / body mean / body std / late)
  - Independently normalized `>250 Hz` growl-band Log-Mel profile (mean-centered so
    exact vowel formants, metallic comb peaks, and distortion harmonics are never
    drowned out by a 90%+ sub-bass fundamental)
  - `>250 Hz` modulation spectrum (0.5-24 Hz envelope FFT + oscillation rate) so
    smooth single growls never match fast 16th-note stutters or static sustains
  - Full-band + `>250 Hz` temporal RMS loudness envelopes and 4-band spectral balance
  - Spectral brightness centroid, flux, and gentle active-duration cue

Unlike genre-level embeddings (e.g. CLAP trained on 10s full songs), this
directly separates fine-grained synth bass timbres, mid/high growl character,
sub weight, envelope shape, and LFO modulation rate.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch

from src.audio.normalize import pad_or_trim, resample_audio, to_mono_float32
from src.model.encoder import build_mel_filterbank

ACOUSTIC_EMBEDDER_VERSION = 2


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


def _block_normalize(vec: np.ndarray, weight: float, center: bool = False) -> np.ndarray:
    """Optionally mean-center and L2-scale a feature block to a controlled weight."""
    v = np.asarray(vec, dtype=np.float32)
    if center and v.size > 1:
        v = v - float(np.mean(v))
    norm = float(np.linalg.norm(v))
    if norm < 1e-8:
        return np.zeros_like(v, dtype=np.float32)
    return (v / norm) * float(weight)


def compute_modulation_descriptor(
    frame_rms: np.ndarray,
    frame_rate_hz: float,
    n_mod_bands: int = 12,
    f_min_hz: float = 0.5,
    f_max_hz: float = 24.0,
) -> np.ndarray:
    """Compute a compact modulation-rate descriptor from a short-time RMS envelope.

    Distinguishes static sustains (0 Hz), slow wobbles (1-4 Hz), fast LFO/stutter
    patterns (6-20 Hz), and overall modulation depth/crossing rate.
    """
    env = np.asarray(frame_rms, dtype=np.float64).reshape(-1)
    out_dim = n_mod_bands + 2
    if env.size < 4 or float(np.max(env)) < 1e-8:
        return np.zeros(out_dim, dtype=np.float32)

    env_norm = env / (float(np.max(env)) + 1e-10)
    mean_val = float(np.mean(env_norm))
    std_val = float(np.std(env_norm))
    mod_depth = float(np.clip(std_val / max(mean_val, 0.05), 0.0, 2.0))

    # Upward crossings of 0.40 * peak per second (strongly flags 16th-note stutters)
    dur_sec = max(env_norm.size / max(float(frame_rate_hz), 1e-3), 0.1)
    crossings = float(np.sum((env_norm[:-1] < 0.40) & (env_norm[1:] >= 0.40)))
    cross_rate = float(np.log1p(crossings / dur_sec) / 3.0)

    centered = env_norm - mean_val
    window = np.hanning(centered.size)
    n_fft = max(256, 1 << int(np.ceil(np.log2(max(centered.size, 8)))))
    spec = np.abs(np.fft.rfft(centered * window, n=n_fft)) ** 2
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / max(float(frame_rate_hz), 1e-3))

    hi_hz = min(float(f_max_hz), 0.49 * float(frame_rate_hz))
    lo_hz = min(float(f_min_hz), hi_hz * 0.5)
    edges = np.geomspace(max(lo_hz, 0.1), max(hi_hz, 0.5), n_mod_bands + 1)

    bands = np.zeros(n_mod_bands, dtype=np.float64)
    for i in range(n_mod_bands):
        if i == n_mod_bands - 1:
            mask = (freqs >= edges[i]) & (freqs <= edges[i + 1])
        else:
            mask = (freqs >= edges[i]) & (freqs < edges[i + 1])
        if np.any(mask):
            bands[i] = float(np.sum(spec[mask]))

    # Normalize relative to DC + AC energy so flat envelopes yield near-zero modulation bands
    dc_energy = float(np.sum((env_norm * window) ** 2)) + 1e-10
    total_mod = float(np.sum(bands))
    band_rel = np.log10((bands / max(dc_energy, total_mod + 1e-10)) + 1e-4)
    band_scaled = np.clip((band_rel + 4.0) / 4.0, 0.0, 1.0)

    return np.concatenate(
        [
            band_scaled.astype(np.float32),
            np.array([mod_depth, cross_rate], dtype=np.float32),
        ],
        axis=0,
    )


class AcousticAudioEmbedder:
    """Fast perceptual spectral, growl-band, & modulation embedder for synth one-shots."""

    def __init__(
        self,
        sample_rate: int = 44100,
        duration_sec: float = 2.0,
        n_fft: int = 2048,
        hop_length: int = 512,
        n_mels: int = 64,
        n_growl_mels: int = 40,
        growl_f_min: float = 250.0,
        n_env_bins: int = 32,
    ) -> None:
        self.sample_rate = int(sample_rate)
        self.num_samples = int(round(sample_rate * duration_sec))
        self.n_fft = int(n_fft)
        self.hop_length = int(hop_length)
        self.n_mels = int(n_mels)
        self.n_growl_mels = int(n_growl_mels)
        self.growl_f_min = float(growl_f_min)
        self.n_env_bins = int(n_env_bins)

        nyquist = self.sample_rate / 2.0
        f_max = min(16000.0, nyquist)
        self._window = torch.hann_window(self.n_fft, dtype=torch.float32)
        self._mel_basis = build_mel_filterbank(
            sample_rate=self.sample_rate,
            n_fft=self.n_fft,
            n_mels=self.n_mels,
            f_min=min(25.0, f_max * 0.5),
            f_max=f_max,
        )
        self._growl_mel_basis = build_mel_filterbank(
            sample_rate=self.sample_rate,
            n_fft=self.n_fft,
            n_mels=self.n_growl_mels,
            f_min=min(self.growl_f_min, f_max * 0.5),
            f_max=f_max,
        )
        self._freqs = np.linspace(0.0, nyquist, self.n_fft // 2 + 1, dtype=np.float32)
        self._growl_freq_mask = (self._freqs >= self.growl_f_min) & (self._freqs <= f_max)
        self._band_masks = [
            (self._freqs >= 25.0) & (self._freqs < 120.0),      # sub
            (self._freqs >= 120.0) & (self._freqs < 500.0),     # low-mid
            (self._freqs >= 500.0) & (self._freqs < 2500.0),    # growl / formant mid
            (self._freqs >= 2500.0) & (self._freqs <= 16000.0), # presence / fizz
        ]

    @staticmethod
    def _stretched_envelope(values: np.ndarray, n_bins: int = 16) -> np.ndarray:
        """Compress a 1D non-negative RMS/amplitude trajectory into `n_bins` relative dB bins."""
        arr = np.asarray(values, dtype=np.float64).reshape(-1)
        if arr.size == 0:
            return np.zeros(n_bins, dtype=np.float32)
        edges = np.linspace(0, arr.size, n_bins + 1, dtype=int)
        env = np.empty(n_bins, dtype=np.float32)
        for i in range(n_bins):
            s = int(edges[i])
            e = max(s + 1, int(edges[i + 1]))
            seg = arr[s : min(e, arr.size)]
            env[i] = float(np.sqrt(np.mean(seg * seg) + 1e-12)) if seg.size else 0.0
        env_max = float(np.max(env)) + 1e-10
        env_db = 20.0 * np.log10(np.maximum(env / env_max, 1e-3))
        return ((env_db + 30.0) / 30.0).astype(np.float32)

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
        growl_mel_full = torch.matmul(self._growl_mel_basis, power).numpy()  # (n_growl_mels, T)
        power_np = power.numpy()
        n_frames = mel.shape[1]

        # Identify active (audible) frames (> -25 dB relative to loudest frame)
        frame_energy = np.sum(power_np, axis=0) + 1e-12
        frame_db = 10.0 * np.log10(frame_energy / (float(np.max(frame_energy)) + 1e-12))
        active = np.flatnonzero(frame_db >= -25.0)
        if active.size < 4:
            active = np.arange(n_frames)

        # ------------------------------------------------------------------
        # 1. Full-band Log-Mel profile (captures sub + overall spectral balance)
        # ------------------------------------------------------------------
        active_mel = mel[:, active]
        mel_max = float(np.max(active_mel)) + 1e-10
        mel_db = 10.0 * np.log10(np.maximum(active_mel / mel_max, 1e-6))
        mel_norm = (mel_db + 30.0) / 30.0  # [-1.0, +1.0]

        n_act = mel_norm.shape[1]
        k_atk = max(2, min(n_act, int(round(0.25 * n_act))))
        atk_mel = mel_norm[:, :k_atk].mean(axis=1)
        body_mel_mean = mel_norm.mean(axis=1)
        body_mel_std = mel_norm.std(axis=1)
        late_mel = mel_norm[:, max(0, n_act // 2) :].mean(axis=1)

        # ------------------------------------------------------------------
        # 2. Independently normalized >250 Hz growl-band timbre & modulation
        #    (immune to 90%+ sub-bass dominance!)
        # ------------------------------------------------------------------
        active_power = power_np[:, active]
        total_energy = float(np.sum(active_power)) + 1e-10
        growl_frame_power = np.sum(active_power[self._growl_freq_mask], axis=0)
        growl_energy_ratio = float(np.sum(growl_frame_power)) / total_energy
        # Smooth gate in [0, 1]: 0.0 for pure sine sub (<-45 dB >250Hz), 1.0 for audible growls (>-20 dB)
        growl_gate = float(np.clip((np.log10(growl_energy_ratio + 1e-7) + 4.5) / 2.5, 0.0, 1.0))

        active_growl_mel = growl_mel_full[:, active]
        growl_max = float(np.max(active_growl_mel)) + 1e-10
        growl_db = 10.0 * np.log10(np.maximum(active_growl_mel / growl_max, 1e-6))
        growl_norm = (growl_db + 30.0) / 30.0

        growl_atk = growl_norm[:, :k_atk].mean(axis=1)
        growl_body_mean = growl_norm.mean(axis=1)
        growl_body_std = growl_norm.std(axis=1)
        growl_late = growl_norm[:, max(0, n_act // 2) :].mean(axis=1)

        growl_frame_rms = np.sqrt(np.maximum(growl_frame_power, 0.0) + 1e-12)
        growl_env_norm = self._stretched_envelope(growl_frame_rms, n_bins=16)
        frame_rate_hz = float(self.sample_rate) / float(self.hop_length)
        growl_mod = compute_modulation_descriptor(growl_frame_rms, frame_rate_hz=frame_rate_hz)

        # ------------------------------------------------------------------
        # 3. Full-band envelope, 4-band energy, brightness/flux, & duration cue
        # ------------------------------------------------------------------
        act_start = max(0, int(active[0]) * self.hop_length)
        act_end = min(self.num_samples, (int(active[-1]) + 1) * self.hop_length)
        act_audio = mono[act_start:act_end] if act_end > act_start + 16 else mono
        env_norm = self._stretched_envelope(act_audio, n_bins=16)

        band_feats = np.array(
            [
                np.log10(float(np.sum(active_power[mask])) / total_energy + 1e-5)
                for mask in self._band_masks
            ],
            dtype=np.float32,
        )
        band_feats = (band_feats + 2.0) / 2.0

        mel_diff = (
            np.diff(mel_norm, axis=1)
            if n_act > 1
            else np.zeros((self.n_mels, 1), dtype=np.float32)
        )
        flux_mean = float(np.mean(np.abs(mel_diff)))
        flux_std = float(np.std(np.abs(mel_diff)))
        spec_mag = np.sqrt(active_power + 1e-12)
        mag_sum = np.sum(spec_mag, axis=0) + 1e-10
        centroid_hz = np.sum(self._freqs[:, None] * spec_mag, axis=0) / mag_sum
        centroid_log = (np.log2(np.clip(centroid_hz, 30.0, 16000.0)) - 8.0) / 4.0

        # Growl-band spectral centroid (captures metallic/vowel pitch center above 250 Hz)
        g_mag = spec_mag[self._growl_freq_mask]
        g_freqs = self._freqs[self._growl_freq_mask]
        g_cent_hz = np.sum(g_freqs[:, None] * g_mag, axis=0) / (np.sum(g_mag, axis=0) + 1e-10)
        g_cent_log = (np.log2(np.clip(g_cent_hz, self.growl_f_min, 16000.0)) - 10.0) / 3.0

        dynamics_feats = np.array(
            [
                float(np.mean(centroid_log)),
                float(np.std(centroid_log)),
                flux_mean * 4.0 - 0.5,
                flux_std * 4.0 - 0.5,
                float(np.mean(g_cent_log)) * growl_gate,
                float(np.std(g_cent_log)) * growl_gate,
            ],
            dtype=np.float32,
        )

        # Gentle duration cue (does not disqualify sustained presets on short MIDI slices)
        active_dur_sec = float((act_end - act_start) / float(self.sample_rate))
        dur_feats = np.array(
            [
                float(np.clip(active_dur_sec / 1.5, 0.0, 1.0)),
                growl_gate,
            ],
            dtype=np.float32,
        )

        # Combine full-band + sub-invariant >250 Hz growl timbre + modulation spectrum.
        # Mean-centering the >250 Hz Mel blocks emphasizes exact formant/comb peak locations.
        g_w = growl_gate
        combined = np.concatenate(
            [
                _block_normalize(atk_mel, weight=0.9),
                _block_normalize(body_mel_mean, weight=1.4),
                _block_normalize(body_mel_std, weight=0.8),
                _block_normalize(late_mel, weight=0.7),
                _block_normalize(growl_atk, weight=1.2 * g_w, center=True),
                _block_normalize(growl_body_mean, weight=2.1 * g_w, center=True),
                _block_normalize(growl_body_std, weight=0.9 * g_w),
                _block_normalize(growl_late, weight=1.1 * g_w, center=True),
                _block_normalize(growl_env_norm, weight=0.9 * g_w),
                _block_normalize(growl_mod, weight=1.6 * g_w),
                _block_normalize(env_norm, weight=0.5),
                _block_normalize(band_feats, weight=1.2),
                _block_normalize(dynamics_feats, weight=0.8),
                _block_normalize(dur_feats, weight=0.35),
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
