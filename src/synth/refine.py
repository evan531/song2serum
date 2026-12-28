"""Closed-loop "Serum-in-the-Loop" Multi-Resolution Spectral Refinement.

Refines a starting Serum 2 preset (or multi-start set of retrieved presets)
directly against a target Dry One-Shot audio clip by repeatedly rendering
through `SerumHost` and minimizing a fast multi-resolution perceptual spectral
distance (~2-4 ms/eval on CPU):

1. Phase 1 (Multi-Start Tournament):
   Evaluates candidate `.SerumPreset` files (both pure preset knobs and
   optional neural-blended knobs) and selects the lowest-distance starting
   preset/parameter state.
2. Phase 2 (Adaptive `(1+1)-ES` + Targeted Coordinate Moves):
   Performs strictly monotone derivative-free optimization over active,
   un-gated continuous parameters with adaptive step size `sigma` and
   periodic 1-2 knob coordinate moves for sharp resonant peaks.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.audio.normalize import pad_or_trim, peak_normalize, to_mono_float32
from src.config import AudioContract, ParamSpec, SynthConfig
from src.model.acoustic_encoder import _align_to_onset, compute_modulation_descriptor
from src.model.encoder import build_mel_filterbank
from src.synth.host import SerumHost

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover - optional fallback if tqdm unavailable
    tqdm = None  # type: ignore[assignment]


_INVALID_NON_FINITE_LOSS = 1e6
_INVALID_SILENT_LOSS = 1e5


# Additional pro Serum 2 sound-shaping controls (Macros, Filter 2, FX Rack)
# tuned during closed-loop Serum-in-the-Loop refinement when exposed by Serum2.vst3.
_FILTER2_ON_SPEC = ParamSpec(
    name="filter_2_on",
    vst_param_name="filter_2_on",
    vst_index=214,
    type="categorical",
    num_classes=2,
)
EXTRA_REFINEMENT_SPECS: tuple[ParamSpec, ...] = (
    ParamSpec(name="macro_1", vst_param_name="macro_1", vst_index=440, type="continuous"),
    ParamSpec(name="macro_2", vst_param_name="macro_2", vst_index=441, type="continuous"),
    ParamSpec(name="macro_3", vst_param_name="macro_3", vst_index=442, type="continuous"),
    ParamSpec(name="macro_4", vst_param_name="macro_4", vst_index=443, type="continuous"),
    ParamSpec(name="filter_2_cutoff", vst_param_name="filter_2_freq_hz", vst_index=216, type="continuous", gated_by="filter_2_on"),
    ParamSpec(name="filter_2_resonance", vst_param_name="filter_2_res", vst_index=217, type="continuous", gated_by="filter_2_on"),
    ParamSpec(name="filter_2_drive", vst_param_name="filter_2_drive", vst_index=218, type="continuous", gated_by="filter_2_on"),
    ParamSpec(name="filter_2_mix", vst_param_name="filter_2_wet", vst_index=220, type="continuous", gated_by="filter_2_on"),
    ParamSpec(name="fx_main_param_1", vst_param_name="fx_main_param_1", vst_index=471, type="continuous"),
    ParamSpec(name="fx_main_param_2", vst_param_name="fx_main_param_2", vst_index=472, type="continuous"),
    ParamSpec(name="fx_main_param_3", vst_param_name="fx_main_param_3", vst_index=473, type="continuous"),
    ParamSpec(name="fx_main_param_4", vst_param_name="fx_main_param_4", vst_index=474, type="continuous"),
    ParamSpec(name="fx_main_param_5", vst_param_name="fx_main_param_5", vst_index=475, type="continuous"),
    ParamSpec(name="fx_main_param_6", vst_param_name="fx_main_param_6", vst_index=476, type="continuous"),
    ParamSpec(name="fx_main_param_7", vst_param_name="fx_main_param_7", vst_index=477, type="continuous"),
    ParamSpec(name="fx_main_param_8", vst_param_name="fx_main_param_8", vst_index=478, type="continuous"),
)


@dataclass
class RefinementResult:
    """Result returned by `refine_preset_audio()`."""

    best_params: dict[str, float]
    best_preset_path: Path | None
    initial_loss: float
    final_loss: float
    improvement_pct: float
    steps_run: int
    accepted_steps: int
    best_audio: np.ndarray
    extra_params: dict[str, float] = field(default_factory=dict)
    render_midi_note: int | None = None
    render_note_duration_sec: float | None = None


class MultiResolutionSpectralDistance:
    """Fast multi-resolution perceptual spectral + tonal + envelope distance.

    Evaluates distance strictly over the target clip's detected active duration
    `[0, active_end]` (onset-aligned, clamped to `[min(0.25s, len), 1.6s]`) so
    a short sliced hit padded with silence is not penalized against a sustained
    Serum render lasting past the target's end.

    Precomputes all target representations in `__init__` so each `score()` call
    runs in ~2-4 ms on CPU.
    """

    _SCALES: tuple[tuple[int, int, int], ...] = (
        (512, 128, 48),   # crisp transient / attack resolution
        (2048, 512, 64),  # deep bass / formant resolution
    )
    _BAND_EDGES_HZ: tuple[tuple[float, float], ...] = (
        (25.0, 120.0),     # sub
        (120.0, 500.0),    # low-mid
        (500.0, 2500.0),   # growl / formant mid
        (2500.0, 16000.0), # presence / high-fizz
    )
    _ENV_BINS: int = 16
    _ACTIVE_THRESHOLD_DB: float = -28.0
    _MIN_ACTIVE_SEC: float = 0.25
    _MAX_ACTIVE_SEC: float = 1.6
    _TAIL_PAD_SEC: float = 0.35
    _GROWL_F_MIN_HZ: float = 250.0
    _GROWL_N_MELS: int = 40

    def __init__(
        self,
        target_audio: np.ndarray,
        sample_rate: int = 44100,
    ) -> None:
        self.sample_rate = int(sample_rate)
        if self.sample_rate <= 0:
            raise ValueError(f"sample_rate must be positive, got {sample_rate}.")

        raw = (
            target_audio.detach().cpu().numpy()
            if isinstance(target_audio, torch.Tensor)
            else np.asarray(target_audio)
        )
        target_mono = to_mono_float32(raw)
        if target_mono.size == 0:
            raise ValueError("target_audio must not be empty.")
        if not np.all(np.isfinite(target_mono)):
            raise ValueError("target_audio contains NaN or Inf values.")

        target_mono = _align_to_onset(target_mono, self.sample_rate)
        self.active_end_samples: int = self._detect_active_end(target_mono)
        self.active_duration_sec: float = self.active_end_samples / float(self.sample_rate)
        # Include a short post-note tail window so sustained/ringing tails are penalized
        # once Serum's MIDI note duration is matched to `active_duration_sec`.
        tail_samples = int(round(self._TAIL_PAD_SEC * self.sample_rate))
        self.score_end_samples: int = min(
            int(target_mono.shape[0]),
            self.active_end_samples + tail_samples,
        )

        target_act = pad_or_trim(target_mono, self.score_end_samples)
        peak = float(np.max(np.abs(target_act)))
        if peak > 1e-7:
            target_act = (target_act / peak).astype(np.float32, copy=False)

        # Precompute STFT windows, Mel filterbanks, >250 Hz growl filterbank, and 4-band slices
        self._windows: list[torch.Tensor] = []
        self._mel_bases: list[torch.Tensor] = []
        nyquist = self.sample_rate / 2.0
        f_max = min(16000.0, nyquist)
        for n_fft, _hop, n_mels in self._SCALES:
            self._windows.append(torch.hann_window(n_fft, dtype=torch.float32))
            self._mel_bases.append(
                build_mel_filterbank(
                    sample_rate=self.sample_rate,
                    n_fft=n_fft,
                    n_mels=n_mels,
                    f_min=min(25.0, f_max * 0.5),
                    f_max=f_max,
                )
            )

        coarse_n_fft, coarse_hop, _ = self._SCALES[-1]
        self._coarse_frame_rate_hz: float = float(self.sample_rate) / float(coarse_hop)
        self._growl_mel_basis: torch.Tensor = build_mel_filterbank(
            sample_rate=self.sample_rate,
            n_fft=coarse_n_fft,
            n_mels=self._GROWL_N_MELS,
            f_min=min(self._GROWL_F_MIN_HZ, f_max * 0.5),
            f_max=f_max,
        )
        freqs = np.linspace(0.0, nyquist, coarse_n_fft // 2 + 1, dtype=np.float64)
        self._growl_freq_mask = (freqs >= self._GROWL_F_MIN_HZ) & (freqs <= f_max)
        self._band_slices: list[tuple[int, int]] = []
        for idx, (f_lo, f_hi) in enumerate(self._BAND_EDGES_HZ):
            hi_bound = min(f_hi, nyquist)
            if idx == len(self._BAND_EDGES_HZ) - 1:
                bins = np.flatnonzero((freqs >= f_lo) & (freqs <= hi_bound))
            else:
                bins = np.flatnonzero((freqs >= f_lo) & (freqs < hi_bound))
            if bins.size > 0:
                self._band_slices.append((int(bins[0]), int(bins[-1]) + 1))
            else:
                self._band_slices.append((0, 0))

        self._env_edges = np.linspace(
            0, self.score_end_samples, self._ENV_BINS + 1, dtype=np.int64
        )

        # Precompute target features across all scales, bands, >250 Hz growl, modulation, and envelope
        with torch.no_grad():
            (
                self._target_mel_dbs,
                self._target_log_mags,
                self._target_log_mag_norms,
                self._target_band_lin,
                self._target_band_log,
                self._target_growl_mel_db,
                self._target_growl_env,
                self._target_growl_mod,
                self._target_growl_gate,
            ) = self._extract_spectral_features(target_act)
        self._target_env_lin, self._target_env_db = self._extract_envelope(target_act)

    def _detect_active_end(self, aligned_audio: np.ndarray) -> int:
        n_samples = int(aligned_audio.shape[0])
        min_samples = min(int(round(self._MIN_ACTIVE_SEC * self.sample_rate)), n_samples)
        max_samples = min(int(round(self._MAX_ACTIVE_SEC * self.sample_rate)), n_samples)

        frame_len = min(1024, n_samples)
        frame_hop = max(1, min(256, frame_len // 4))

        if n_samples >= frame_len and frame_len > 0:
            n_frames = 1 + (n_samples - frame_len) // frame_hop
            stride = aligned_audio.strides[0]
            frames = np.lib.stride_tricks.as_strided(
                aligned_audio,
                shape=(n_frames, frame_len),
                strides=(frame_hop * stride, stride),
            )
            frame_energy = np.mean(frames * frames, axis=1, dtype=np.float64) + 1e-12
        else:
            frame_energy = np.array(
                [float(np.mean(aligned_audio * aligned_audio, dtype=np.float64)) + 1e-12],
                dtype=np.float64,
            )

        max_energy = float(np.max(frame_energy))
        if max_energy <= 1e-11:
            return max(1, max_samples)

        frame_db = 10.0 * np.log10(frame_energy / max_energy)
        active = np.flatnonzero(frame_db >= self._ACTIVE_THRESHOLD_DB)
        if active.size == 0:
            raw_end = max_samples
        else:
            raw_end = (int(active[-1]) + 1) * frame_hop

        return max(1, int(np.clip(raw_end, min_samples, max_samples)))

    def _extract_spectral_features(
        self,
        active_audio: np.ndarray,
    ) -> tuple[
        list[torch.Tensor],
        list[torch.Tensor],
        list[float],
        np.ndarray,
        np.ndarray,
        torch.Tensor,
        np.ndarray,
        np.ndarray,
        float,
    ]:
        wav_base = torch.from_numpy(np.ascontiguousarray(active_audio, dtype=np.float32))
        n_act = int(wav_base.shape[0])

        mel_dbs: list[torch.Tensor] = []
        log_mags: list[torch.Tensor] = []
        log_mag_norms: list[float] = []
        coarse_power: torch.Tensor | None = None

        for scale_idx, (n_fft, hop_length, _n_mels) in enumerate(self._SCALES):
            if n_act < n_fft:
                wav = torch.nn.functional.pad(wav_base, (0, n_fft - n_act))
            else:
                wav = wav_base

            stft = torch.stft(
                wav,
                n_fft=n_fft,
                hop_length=hop_length,
                win_length=n_fft,
                window=self._windows[scale_idx],
                center=True,
                return_complex=True,
            )
            power = stft.real.pow(2) + stft.imag.pow(2)  # (F, T)
            mag = torch.sqrt(power + 1e-12)
            log_mag = torch.log1p(mag)

            mel = torch.matmul(self._mel_bases[scale_idx], power)  # (M, T)
            mel_peak = mel.max().clamp_min(1e-10)
            mel_db = 10.0 * torch.log10((mel / mel_peak).clamp_min(1e-6))

            mel_dbs.append(mel_db)
            log_mags.append(log_mag)
            log_mag_norms.append(float(torch.linalg.norm(log_mag).item()))

            if scale_idx == len(self._SCALES) - 1:
                coarse_power = power

        assert coarse_power is not None
        band_energies = np.empty(len(self._band_slices), dtype=np.float64)
        for i, (s, e) in enumerate(self._band_slices):
            band_energies[i] = float(coarse_power[s:e].sum().item()) if e > s else 0.0

        total_band_energy = float(np.sum(band_energies))
        if total_band_energy > 1e-12:
            band_lin = (band_energies / total_band_energy).astype(np.float32)
        else:
            band_lin = np.full(len(self._band_slices), 0.25, dtype=np.float32)
        band_log = (np.log10(band_lin.astype(np.float64) + 1e-4) / 4.0).astype(np.float32)

        # Independently normalized >250 Hz growl-band Mel + temporal envelope + modulation spectrum
        growl_mel = torch.matmul(self._growl_mel_basis, coarse_power)
        growl_peak = growl_mel.max().clamp_min(1e-10)
        growl_mel_db = 10.0 * torch.log10((growl_mel / growl_peak).clamp_min(1e-6))

        coarse_np = coarse_power.numpy()
        growl_frame_power = np.sum(coarse_np[self._growl_freq_mask], axis=0, dtype=np.float64)
        growl_ratio = float(np.sum(growl_frame_power)) / (total_band_energy + 1e-12)
        growl_gate = float(np.clip((np.log10(growl_ratio + 1e-7) + 4.5) / 2.5, 0.0, 1.0))

        growl_frame_rms = np.sqrt(np.maximum(growl_frame_power, 0.0) + 1e-12)
        g_edges = np.linspace(0, growl_frame_rms.size, self._ENV_BINS + 1, dtype=np.int64)
        g_env = np.empty(self._ENV_BINS, dtype=np.float64)
        for i in range(self._ENV_BINS):
            gs = int(g_edges[i])
            ge = max(gs + 1, int(g_edges[i + 1]))
            seg = growl_frame_rms[gs : min(ge, growl_frame_rms.size)]
            g_env[i] = float(np.mean(seg)) if seg.size else 0.0
        g_env_norm = (g_env / (float(np.max(g_env)) + 1e-10)).astype(np.float32)
        growl_mod = compute_modulation_descriptor(
            growl_frame_rms, frame_rate_hz=self._coarse_frame_rate_hz
        )

        return (
            mel_dbs,
            log_mags,
            log_mag_norms,
            band_lin,
            band_log,
            growl_mel_db,
            g_env_norm,
            growl_mod,
            growl_gate,
        )

    def _extract_envelope(self, active_audio: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        sq = active_audio.astype(np.float64) * active_audio.astype(np.float64)
        env = np.empty(self._ENV_BINS, dtype=np.float64)
        n_len = int(sq.shape[0])
        for i in range(self._ENV_BINS):
            start = int(self._env_edges[i])
            end = max(start + 1, int(self._env_edges[i + 1]))
            start = min(start, n_len - 1)
            end = min(end, n_len)
            env[i] = math.sqrt(float(np.mean(sq[start:end])) + 1e-12)

        env_max = float(np.max(env)) + 1e-10
        env_lin = (env / env_max).astype(np.float32)
        env_db = (20.0 * np.log10(np.maximum(env_lin, 1e-3)) / 60.0).astype(np.float32)
        return env_lin, env_db

    def score(self, candidate_audio: np.ndarray) -> float:
        """Compute scalar multi-resolution spectral distance (0.0 = identical)."""
        raw = (
            candidate_audio.detach().cpu().numpy()
            if isinstance(candidate_audio, torch.Tensor)
            else np.asarray(candidate_audio)
        )
        cand_mono = to_mono_float32(raw)
        if cand_mono.size == 0 or not np.all(np.isfinite(cand_mono)):
            return _INVALID_NON_FINITE_LOSS

        cand_mono = _align_to_onset(cand_mono, self.sample_rate)
        cand_act = pad_or_trim(cand_mono, self.score_end_samples)
        peak = float(np.max(np.abs(cand_act)))
        if peak < 1e-7:
            return _INVALID_SILENT_LOSS
        cand_act = (cand_act / peak).astype(np.float32, copy=False)

        with torch.no_grad():
            (
                cand_mel_dbs,
                cand_log_mags,
                _norms,
                cand_band_lin,
                cand_band_log,
                cand_growl_mel_db,
                cand_growl_env,
                cand_growl_mod,
                _cand_growl_gate,
            ) = self._extract_spectral_features(cand_act)
            mel_l1_sum = 0.0
            sc_sum = 0.0
            for idx in range(len(self._SCALES)):
                mel_l1_sum += (
                    float(torch.mean(torch.abs(cand_mel_dbs[idx] - self._target_mel_dbs[idx])).item())
                    / 60.0
                )
                diff_norm = float(
                    torch.linalg.norm(cand_log_mags[idx] - self._target_log_mags[idx]).item()
                )
                sc_sum += diff_norm / (self._target_log_mag_norms[idx] + 1e-6)
            loss_growl_mel = (
                float(torch.mean(torch.abs(cand_growl_mel_db - self._target_growl_mel_db)).item())
                / 60.0
            )

        n_scales = float(len(self._SCALES))
        loss_mel = mel_l1_sum / n_scales
        loss_sc = sc_sum / n_scales

        band_lin_l1 = float(np.mean(np.abs(cand_band_lin - self._target_band_lin)))
        band_log_l1 = float(np.mean(np.abs(cand_band_log - self._target_band_log)))
        loss_bands = 0.5 * band_lin_l1 + 0.5 * band_log_l1

        cand_env_lin, cand_env_db = self._extract_envelope(cand_act)
        env_lin_l1 = float(np.mean(np.abs(cand_env_lin - self._target_env_lin)))
        env_db_l1 = float(np.mean(np.abs(cand_env_db - self._target_env_db)))
        loss_env = 0.5 * env_lin_l1 + 0.5 * env_db_l1

        loss_growl_env = float(np.mean(np.abs(cand_growl_env - self._target_growl_env)))
        loss_growl_mod = float(np.mean(np.abs(cand_growl_mod - self._target_growl_mod)))
        growl_loss = (
            0.9 * loss_growl_mel + 0.55 * loss_growl_env + 0.55 * loss_growl_mod
        )

        total = (
            1.0 * loss_mel
            + 0.45 * loss_sc
            + 0.45 * loss_bands
            + 0.35 * loss_env
            + self._target_growl_gate * growl_loss
        )
        return float(total) if math.isfinite(total) else _INVALID_NON_FINITE_LOSS


def _blend_params(
    config: SynthConfig,
    base_params: dict[str, float],
    neural_params: dict[str, float],
    blend: float,
) -> dict[str, float]:
    """Blend base preset parameters with neural predictions respecting parameter types."""
    alpha = float(np.clip(blend, 0.0, 1.0))
    blended: dict[str, float] = {}
    for spec in config.parameters:
        has_base = spec.name in base_params
        has_neural = spec.name in neural_params
        if not has_base and not has_neural:
            continue
        base_val = float(
            np.clip(base_params[spec.name] if has_base else neural_params[spec.name], 0.0, 1.0)
        )
        neural_val = float(
            np.clip(neural_params[spec.name] if has_neural else base_val, 0.0, 1.0)
        )
        if spec.type == "continuous":
            lo, hi = spec.value_range
            val = (1.0 - alpha) * base_val + alpha * neural_val
            blended[spec.name] = float(np.clip(val, lo, hi))
        else:
            blended[spec.name] = neural_val if alpha >= 0.5 else base_val
    return blended


def _render_candidate(
    host: SerumHost,
    contract: AudioContract,
    midi_note: int | None = None,
    note_duration_sec: float | None = None,
) -> tuple[np.ndarray, bool, float]:
    """Render raw audio from `host`, check finiteness & raw RMS, and return peak-normalized clip."""
    try:
        try:
            raw = host.render_note(
                contract=contract,
                midi_note=midi_note,
                note_duration_sec=note_duration_sec,
                normalize=False,
            )
        except TypeError:
            try:
                raw = host.render_note(
                    contract=contract, midi_note=midi_note, normalize=False
                )
            except TypeError:
                try:
                    raw = host.render_note(contract=contract, normalize=False)
                except TypeError:
                    raw = host.render_note(contract=contract)
    except Exception:
        return np.zeros(contract.num_samples, dtype=np.float32), False, 0.0

    mono = pad_or_trim(to_mono_float32(raw), contract.num_samples)
    if not np.all(np.isfinite(mono)):
        return np.zeros(contract.num_samples, dtype=np.float32), False, 0.0

    rms = float(math.sqrt(float(np.mean(mono.astype(np.float64) ** 2))))
    norm_audio, _ = peak_normalize(mono, target_peak=0.99)
    return norm_audio, True, rms


def _evaluate_current_state(
    host: SerumHost,
    config: SynthConfig,
    scorer: MultiResolutionSpectralDistance,
    min_rms: float,
    midi_note: int | None = None,
    note_duration_sec: float | None = None,
) -> tuple[float, bool, np.ndarray, float]:
    """Render and score the host's current state; returns `(loss, is_valid, norm_audio, rms)`."""
    norm_audio, is_finite, rms = _render_candidate(
        host,
        config.audio_contract,
        midi_note=midi_note,
        note_duration_sec=note_duration_sec,
    )
    if not is_finite:
        return _INVALID_NON_FINITE_LOSS, False, norm_audio, 0.0
    if rms < min_rms:
        return _INVALID_SILENT_LOSS, False, norm_audio, rms

    loss = float(scorer.score(norm_audio))
    is_valid = math.isfinite(loss) and loss < _INVALID_SILENT_LOSS
    if not math.isfinite(loss):
        loss = _INVALID_NON_FINITE_LOSS
    return loss, is_valid, norm_audio, rms


def _get_active_extra_specs(host: SerumHost) -> tuple[list[ParamSpec], dict[str, float]]:
    """Return active Serum 2 extra controls (Macros, Filter 2, FX Main) if exposed by live VST3."""
    if not (
        hasattr(host, "_plugin")
        and host._plugin is not None
        and hasattr(host._plugin, "parameters")
        and hasattr(host, "get_param")
        and hasattr(host, "set_param")
    ):
        return [], {}

    live_params = host._plugin.parameters
    filter2_active = True
    try:
        filter2_active = host.get_param(_FILTER2_ON_SPEC) >= 0.5
    except Exception:
        filter2_active = False

    active_specs: list[ParamSpec] = []
    values: dict[str, float] = {}
    for spec in EXTRA_REFINEMENT_SPECS:
        if spec.gated_by == "filter_2_on" and not filter2_active:
            continue
        if spec.vst_param_name not in live_params:
            continue
        try:
            values[spec.name] = float(host.get_param(spec))
            active_specs.append(spec)
        except Exception:
            continue
    return active_specs, values


def _get_active_continuous_specs(
    host: SerumHost,
    config: SynthConfig,
    params: dict[str, float],
) -> list[ParamSpec]:
    """Identify continuous `ParamSpec`s active in both Serum's current mode and `gated_by` state."""
    live_plugin_params: Any | None = None
    if (
        hasattr(host, "_plugin")
        and host._plugin is not None
        and hasattr(host._plugin, "parameters")
    ):
        live_plugin_params = host._plugin.parameters

    active: list[ParamSpec] = []
    for spec in config.continuous_params:
        if spec.value_range[1] <= spec.value_range[0]:
            continue
        if spec.gated_by is not None and float(params.get(spec.gated_by, 1.0)) < 0.5:
            continue
        if live_plugin_params is not None:
            if hasattr(host, "resolve_param"):
                try:
                    info = host.resolve_param(spec)
                except (KeyError, IndexError):
                    continue
                if info.name not in live_plugin_params:
                    continue
            else:
                if (
                    spec.vst_param_name not in live_plugin_params
                    and spec.name not in live_plugin_params
                ):
                    continue
        active.append(spec)
    return active


def _is_better_candidate(
    cand_valid: bool,
    cand_loss: float,
    best_valid: bool,
    best_loss: float,
) -> bool:
    if cand_valid != best_valid:
        return cand_valid
    return cand_loss < best_loss


def refine_preset_audio(
    host: SerumHost,
    config: SynthConfig,
    target_audio: np.ndarray,
    initial_params: dict[str, float] | None = None,
    candidate_presets: Sequence[Path | str] | None = None,
    neural_params: dict[str, float] | None = None,
    blend: float = 0.35,
    steps: int = 80,
    min_rms: float = 1e-4,
    seed: int = 42,
    show_progress: bool = True,
    render_midi_note: int | None = None,
    render_note_duration_sec: float | None = None,
    include_extra_controls: bool = True,
) -> RefinementResult:
    """Run closed-loop Serum-in-the-Loop spectral refinement against `target_audio`.

    Args:
        host: Active `SerumHost` (or compatible mock host in tests).
        config: Parameter schema and audio contract.
        target_audio: Target mono float32 waveform (44.1 kHz Dry One-Shot).
        initial_params: Optional starting schema parameter dict (used when
            `candidate_presets` is empty/None or no candidate presets load).
        candidate_presets: Optional sequence of candidate `.SerumPreset` paths
            evaluated in Phase 1 (both pure and optional neural-blended).
        neural_params: Optional neural predicted parameters for Phase 1 blending.
        blend: Neural blend weight in `[0.0, 1.0]` for Phase 1 multi-start.
        steps: Number of Phase 2 render/refinement iterations.
        min_rms: Minimum raw RMS required to accept a rendered candidate.
        seed: Random seed for reproducible `(1+1)-ES` / coordinate perturbations.
        show_progress: Whether to display a `tqdm` progress bar during Phase 2.

    Returns:
        `RefinementResult` containing the best preset path, optimized schema
        parameters, loss trajectory stats, and peak-normalized 2.0s preview audio.
    """
    scorer = MultiResolutionSpectralDistance(
        target_audio=target_audio,
        sample_rate=config.audio_contract.sample_rate,
    )
    matched_note_dur = (
        float(render_note_duration_sec)
        if render_note_duration_sec is not None
        else float(
            np.clip(
                scorer.active_duration_sec,
                0.25,
                config.audio_contract.note_duration_sec,
            )
        )
    )
    rng = np.random.default_rng(int(seed))
    blend_alpha = float(np.clip(blend, 0.0, 1.0))

    best_preset_path: Path | None = None
    best_params: dict[str, float] = {}
    best_loss: float = float("inf")
    best_valid: bool = False
    best_audio: np.ndarray = np.zeros(config.audio_contract.num_samples, dtype=np.float32)

    # ------------------------------------------------------------------
    # Phase 1: Multi-Start Tournament
    # ------------------------------------------------------------------
    evaluated_any = False
    if candidate_presets:
        seen_paths: set[str] = set()
        for raw_path in candidate_presets:
            preset_path = Path(raw_path)
            path_key = str(preset_path)
            if path_key in seen_paths:
                continue
            seen_paths.add(path_key)

            if not preset_path.exists():
                continue

            try:
                loaded = bool(host.load_preset(preset_path))
            except Exception:
                loaded = False
            if not loaded:
                continue

            base_params = {
                k: float(v) for k, v in host.get_schema_params(config).items()
            }

            # Evaluate pure preset
            pure_loss, pure_valid, pure_audio, _pure_rms = _evaluate_current_state(
                host=host,
                config=config,
                scorer=scorer,
                min_rms=min_rms,
                midi_note=render_midi_note,
                note_duration_sec=matched_note_dur,
            )
            if not evaluated_any or _is_better_candidate(
                pure_valid, pure_loss, best_valid, best_loss
            ):
                best_preset_path = preset_path
                best_params = dict(base_params)
                best_loss = pure_loss
                best_valid = pure_valid
                best_audio = pure_audio
                evaluated_any = True

            # Evaluate neural-blended variant if requested
            if neural_params and blend_alpha > 0.0:
                blended_params = _blend_params(config, base_params, neural_params, blend_alpha)
                host.set_schema_params(config, blended_params)
                blend_loss, blend_valid, blend_audio, _blend_rms = _evaluate_current_state(
                    host=host,
                    config=config,
                    scorer=scorer,
                    min_rms=min_rms,
                    midi_note=render_midi_note,
                    note_duration_sec=matched_note_dur,
                )
                if _is_better_candidate(blend_valid, blend_loss, best_valid, best_loss):
                    best_preset_path = preset_path
                    best_params = dict(blended_params)
                    best_loss = blend_loss
                    best_valid = blend_valid
                    best_audio = blend_audio

    if not evaluated_any:
        current_params = {
            k: float(v) for k, v in host.get_schema_params(config).items()
        }
        if initial_params is not None:
            start_params = dict(current_params)
            for spec in config.parameters:
                if spec.name in initial_params:
                    lo, hi = spec.value_range
                    start_params[spec.name] = float(
                        np.clip(float(initial_params[spec.name]), lo, hi)
                    )
            host.set_schema_params(config, start_params)
        else:
            start_params = current_params

        start_loss, start_valid, start_audio, _start_rms = _evaluate_current_state(
            host=host,
            config=config,
            scorer=scorer,
            min_rms=min_rms,
            midi_note=render_midi_note,
            note_duration_sec=matched_note_dur,
        )
        best_preset_path = None
        best_params = dict(start_params)
        best_loss = start_loss
        best_valid = start_valid
        best_audio = start_audio

    initial_loss = float(best_loss)

    # ------------------------------------------------------------------
    # Phase 2: Adaptive (1+1)-ES + Targeted Coordinate Moves
    # (Schema continuous knobs + Serum 2 Macros / Filter 2 / FX Main)
    # ------------------------------------------------------------------
    if best_preset_path is not None:
        host.load_preset(best_preset_path)
    host.set_schema_params(config, best_params)

    schema_active_specs = _get_active_continuous_specs(host, config, best_params)
    extra_specs, best_extra_params = (
        _get_active_extra_specs(host) if include_extra_controls else ([], {})
    )
    extra_spec_by_name = {s.name: s for s in extra_specs}
    schema_param_names = {s.name for s in config.parameters}
    active_specs = schema_active_specs + extra_specs

    total_steps = max(0, int(steps))
    steps_run = 0
    accepted_steps = 0
    sigma = 0.18

    if total_steps > 0 and active_specs:
        iterator: Any
        pbar: Any = None
        if show_progress and tqdm is not None:
            pbar = tqdm(
                range(total_steps),
                desc="Refining Serum preset",
                unit="step",
                leave=False,
            )
            iterator = pbar
        else:
            iterator = range(total_steps)

        n_active = len(active_specs)
        for step_idx in iterator:
            steps_run += 1
            trial_params = dict(best_params)
            trial_extra = dict(best_extra_params)

            # Every 3rd step: targeted 1-2 knob coordinate move for resonant peaks / macros
            if (step_idx + 1) % 3 == 0:
                k = 1 if n_active == 1 else int(rng.choice((1, 1, 2)))
            else:
                frac = float(rng.uniform(0.25, 0.45))
                k = max(1, min(n_active, int(round(frac * n_active))))

            chosen_indices = rng.choice(n_active, size=k, replace=False)
            for idx in chosen_indices:
                spec = active_specs[int(idx)]
                lo, hi = spec.value_range
                span = hi - lo
                if spec.name in schema_param_names:
                    cur_val = float(np.clip(best_params.get(spec.name, 0.5 * (lo + hi)), lo, hi))
                else:
                    cur_val = float(np.clip(best_extra_params.get(spec.name, 0.5 * (lo + hi)), lo, hi))
                delta = float(rng.normal(0.0, sigma * span))
                new_val = float(np.clip(cur_val + delta, lo, hi))
                if abs(new_val - cur_val) < 1e-9 and abs(delta) >= 1e-9:
                    new_val = float(np.clip(cur_val - delta, lo, hi))
                if spec.name in schema_param_names:
                    trial_params[spec.name] = new_val
                else:
                    trial_extra[spec.name] = new_val

            host.set_schema_params(config, trial_params)
            for ex_name, ex_val in trial_extra.items():
                host.set_param(extra_spec_by_name[ex_name], ex_val)

            trial_loss, trial_valid, trial_audio, trial_rms = _evaluate_current_state(
                host=host,
                config=config,
                scorer=scorer,
                min_rms=min_rms,
                midi_note=render_midi_note,
                note_duration_sec=matched_note_dur,
            )

            if trial_valid and trial_rms >= min_rms and trial_loss < best_loss:
                best_params = trial_params
                best_extra_params = trial_extra
                best_loss = trial_loss
                best_valid = True
                best_audio = trial_audio
                accepted_steps += 1
                sigma = min(0.30, sigma * 1.15)
            else:
                sigma = max(0.015, sigma * 0.93)

            if pbar is not None:
                pbar.set_postfix(
                    loss=f"{best_loss:.4f}",
                    acc=f"{accepted_steps}/{steps_run}",
                    sigma=f"{sigma:.3f}",
                )

        if pbar is not None:
            pbar.close()

        # Restore host state to the best accepted schema + extra parameters
        host.set_schema_params(config, best_params)
        for ex_name, ex_val in best_extra_params.items():
            host.set_param(extra_spec_by_name[ex_name], ex_val)

    final_loss = float(best_loss)
    improvement_pct = 100.0 * (initial_loss - final_loss) / max(initial_loss, 1e-8)

    return RefinementResult(
        best_params=best_params,
        best_preset_path=best_preset_path,
        initial_loss=initial_loss,
        final_loss=final_loss,
        improvement_pct=float(improvement_pct),
        steps_run=steps_run,
        accepted_steps=accepted_steps,
        best_audio=best_audio,
        extra_params=best_extra_params,
        render_midi_note=render_midi_note,
        render_note_duration_sec=matched_note_dur,
    )
