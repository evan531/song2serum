"""Closed-loop "Serum-in-the-Loop" Multi-Resolution Spectral Refinement.

Refines a starting Serum 2 preset (or multi-start set of retrieved presets)
directly against a target Dry One-Shot audio clip by repeatedly rendering
through `SerumHost` and minimizing a fast sub-ratio-invariant perceptual
spectral distance (~3-5 ms/eval on CPU):

1. Phase 1 (Multi-Start Screening):
   Evaluates candidate `.SerumPreset` files (both pure preset knobs and
   optional neural-blended knobs) over the active hit window.
2. Phase 1b (Top-3 Finalist Mini-Polish Tournament, when `steps >= 30`):
   Gives the top 2-3 distinct Phase 1 finalists a brief adaptive `(1+1)-ES`
   warm-up so strong wavetable/filter matches aren't eliminated by a single
   misaligned cutoff/macro/release knob.
3. Phase 2 (Deep Polish on Winning Finalist):
   Spends the remaining render budget on strictly monotone `(1+1)-ES` +
   targeted 1-2 knob coordinate moves on the winning finalist.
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


# Additional pro Serum 2 sound-shaping controls (Macros 1-8, Warp/Var, Filter 1 Var/XY,
# Filter 2, LFO Phase/Rate, FX Main 1-8) tuned during closed-loop refinement when exposed by Serum2.vst3.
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
    ParamSpec(name="macro_5", vst_param_name="macro_5", vst_index=444, type="continuous"),
    ParamSpec(name="macro_6", vst_param_name="macro_6", vst_index=445, type="continuous"),
    ParamSpec(name="macro_7", vst_param_name="macro_7", vst_index=446, type="continuous"),
    ParamSpec(name="macro_8", vst_param_name="macro_8", vst_index=447, type="continuous"),
    ParamSpec(name="osc_a_warp_var", vst_param_name="a_warp_var", vst_index=54, type="continuous"),
    ParamSpec(name="osc_a_warp_2", vst_param_name="a_warp_2", vst_index=56, type="continuous"),
    ParamSpec(name="osc_b_warp", vst_param_name="b_warp", vst_index=108, type="continuous", gated_by="osc_b_enable"),
    ParamSpec(name="filter_1_var", vst_param_name="filter_1_var", vst_index=208, type="continuous", gated_by="filter_enable"),
    ParamSpec(name="filter_1_x", vst_param_name="filter_1_x", vst_index=211, type="continuous", gated_by="filter_enable"),
    ParamSpec(name="filter_1_y", vst_param_name="filter_1_y", vst_index=212, type="continuous", gated_by="filter_enable"),
    ParamSpec(name="filter_2_cutoff", vst_param_name="filter_2_freq_hz", vst_index=216, type="continuous", gated_by="filter_2_on"),
    ParamSpec(name="filter_2_resonance", vst_param_name="filter_2_res", vst_index=217, type="continuous", gated_by="filter_2_on"),
    ParamSpec(name="filter_2_drive", vst_param_name="filter_2_drive", vst_index=218, type="continuous", gated_by="filter_2_on"),
    ParamSpec(name="filter_2_var", vst_param_name="filter_2_var", vst_index=219, type="continuous", gated_by="filter_2_on"),
    ParamSpec(name="filter_2_mix", vst_param_name="filter_2_wet", vst_index=220, type="continuous", gated_by="filter_2_on"),
    ParamSpec(name="lfo_1_phase", vst_param_name="lfo_1_phase", vst_index=266, type="continuous"),
    ParamSpec(name="lfo_2_rate", vst_param_name="lfo_2_rate", vst_index=267, type="continuous"),
    ParamSpec(name="fx_main_param_1", vst_param_name="fx_main_param_1", vst_index=471, type="continuous"),
    ParamSpec(name="fx_main_param_2", vst_param_name="fx_main_param_2", vst_index=472, type="continuous"),
    ParamSpec(name="fx_main_param_3", vst_param_name="fx_main_param_3", vst_index=473, type="continuous"),
    ParamSpec(name="fx_main_param_4", vst_param_name="fx_main_param_4", vst_index=474, type="continuous"),
    ParamSpec(name="fx_main_param_5", vst_param_name="fx_main_param_5", vst_index=475, type="continuous"),
    ParamSpec(name="fx_main_param_6", vst_param_name="fx_main_param_6", vst_index=476, type="continuous"),
    ParamSpec(name="fx_main_param_7", vst_param_name="fx_main_param_7", vst_index=477, type="continuous"),
    ParamSpec(name="fx_main_param_8", vst_param_name="fx_main_param_8", vst_index=478, type="continuous"),
)

# Discrete timbre switches explored via strictly monotone coordinate hops during Phase 2:
# Osc B FM octave/semitone ratios and Filter 2 type (plus schema `filter_type` & `osc_a_warp_mode`).
EXTRA_DISCRETE_REFINEMENT_SPECS: tuple[ParamSpec, ...] = (
    ParamSpec(name="osc_b_octave", vst_param_name="b_octave_oct", vst_index=78, type="categorical", num_classes=9, gated_by="osc_b_enable"),
    ParamSpec(name="osc_b_semitone", vst_param_name="b_semi_semitones", vst_index=79, type="categorical", num_classes=25, gated_by="osc_b_enable"),
    ParamSpec(name="filter_2_type", vst_param_name="filter_2_type", vst_index=215, type="categorical", num_classes=10, gated_by="filter_2_on"),
)
_SCHEMA_DISCRETE_MOVE_NAMES: frozenset[str] = frozenset({"filter_type", "osc_a_warp_mode"})
_OSC_B_OCTAVE_VALUES: tuple[float, ...] = (0.25, 0.375, 0.5, 0.625, 0.75, 0.875)
_OSC_B_SEMITONE_VALUES: tuple[float, ...] = tuple(
    0.5 + st / 24.0 for st in (-12, -7, -5, 0, 3, 5, 7, 12)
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
    phase1_rankings: list[dict[str, Any]] = field(default_factory=list)
    runner_up_audios: list[tuple[Path, float, np.ndarray]] = field(default_factory=list)
    metric_name: str = "spectral"


class MultiResolutionSpectralDistance:
    """Fast sub-ratio-invariant multi-resolution perceptual spectral distance.

    Evaluates all spectral, formant, centroid-sweep, crest-factor, envelope, and
    modulation features strictly over the target clip's active hit `[0, active_end]`
    so hard-sliced Stage 2 zero-padding never disqualifies presets with natural
    reverb/release decay.

    Independently normalizes the `<250 Hz` sub band and `>=250 Hz` growl/formant
    band so Demucs `bass_full` sub-to-growl level bias neither punishes genuine
    growls nor lets Phase 2 cheat by muting oscillators or closing the filter.
    A separate bounded hinge tail term (`[active_end + 0.12s, active_end + 0.45s]`)
    tolerates natural decay while still penalizing runaway sustains.
    """

    _SCALES: tuple[tuple[int, int], ...] = (
        (512, 128),   # crisp transient / attack resolution
        (2048, 512),  # deep bass / formant resolution
    )
    _GROWL_SUB_BANDS_HZ: tuple[tuple[float, float], ...] = (
        (250.0, 600.0),
        (600.0, 1500.0),
        (1500.0, 4000.0),
        (4000.0, 16000.0),
    )
    _ENV_BINS: int = 16
    _TRAJ_BINS: int = 12
    _ACTIVE_THRESHOLD_DB: float = -28.0
    _MIN_ACTIVE_SEC: float = 0.25
    _MAX_ACTIVE_SEC: float = 1.60
    _TAIL_GRACE_START_SEC: float = 0.12
    _TAIL_PAD_SEC: float = 0.45
    _GROWL_F_MIN_HZ: float = 250.0
    _SUB_N_MELS: int = 24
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
        n_total = int(target_mono.shape[0])
        self.active_end_samples: int = self._detect_active_end(target_mono)
        self.active_duration_sec: float = self.active_end_samples / float(self.sample_rate)

        # Tail RMS window for detecting runaway sustains (does NOT enter spectral terms)
        self.tail_start_samples: int = min(
            n_total,
            self.active_end_samples + int(round(self._TAIL_GRACE_START_SEC * self.sample_rate)),
        )
        self.score_end_samples: int = min(
            n_total,
            self.active_end_samples + int(round(self._TAIL_PAD_SEC * self.sample_rate)),
        )

        nyquist = self.sample_rate / 2.0
        f_max = min(16000.0, nyquist)
        f_split = min(self._GROWL_F_MIN_HZ, f_max * 0.5)

        self._windows: list[torch.Tensor] = []
        self._lo_masks_t: list[torch.Tensor] = []
        self._hi_masks_t: list[torch.Tensor] = []
        for n_fft, _hop in self._SCALES:
            self._windows.append(torch.hann_window(n_fft, dtype=torch.float32))
            f_scale = np.linspace(0.0, nyquist, n_fft // 2 + 1, dtype=np.float64)
            lo_m = (f_scale >= min(25.0, f_split * 0.5)) & (f_scale < f_split)
            hi_m = (f_scale >= f_split) & (f_scale <= f_max)
            if not np.any(lo_m):
                lo_m[0] = True
            if not np.any(hi_m):
                hi_m[-1] = True
            self._lo_masks_t.append(torch.from_numpy(lo_m))
            self._hi_masks_t.append(torch.from_numpy(hi_m))

        coarse_n_fft, coarse_hop = self._SCALES[-1]
        self._coarse_frame_rate_hz: float = float(self.sample_rate) / float(coarse_hop)
        self._sub_mel_basis: torch.Tensor = build_mel_filterbank(
            sample_rate=self.sample_rate,
            n_fft=coarse_n_fft,
            n_mels=self._SUB_N_MELS,
            f_min=min(25.0, f_split * 0.5),
            f_max=f_split,
        )
        self._growl_mel_basis: torch.Tensor = build_mel_filterbank(
            sample_rate=self.sample_rate,
            n_fft=coarse_n_fft,
            n_mels=self._GROWL_N_MELS,
            f_min=f_split,
            f_max=f_max,
        )

        freqs = np.linspace(0.0, nyquist, coarse_n_fft // 2 + 1, dtype=np.float64)
        self._sub_freq_mask = (freqs >= min(25.0, f_split * 0.5)) & (freqs < f_split)
        self._growl_freq_mask = (freqs >= f_split) & (freqs <= f_max)
        self._formant_freq_mask = (freqs >= f_split) & (freqs <= min(4000.0, f_max))
        if not np.any(self._formant_freq_mask):
            self._formant_freq_mask = self._growl_freq_mask.copy()

        self._growl_log_freqs = (
            np.log2(np.maximum(freqs[self._growl_freq_mask], f_split) / max(f_split, 1.0)) / 6.0
        )
        self._growl_sub_slices: list[tuple[int, int]] = []
        for idx, (f_lo, f_hi) in enumerate(self._GROWL_SUB_BANDS_HZ):
            hi_bound = min(f_hi, nyquist)
            if idx == len(self._GROWL_SUB_BANDS_HZ) - 1:
                bins = np.flatnonzero((freqs >= f_lo) & (freqs <= hi_bound))
            else:
                bins = np.flatnonzero((freqs >= f_lo) & (freqs < hi_bound))
            if bins.size > 0:
                self._growl_sub_slices.append((int(bins[0]), int(bins[-1]) + 1))
            else:
                self._growl_sub_slices.append((0, 0))

        self._env_edges = np.linspace(
            0, self.active_end_samples, self._ENV_BINS + 1, dtype=np.int64
        )

        # Precompute target representations once
        with torch.no_grad():
            self._target = self._extract_features(target_mono)
        self._target_growl_gate: float = float(self._target["growl_gate"])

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

    def _extract_features(self, aligned_full: np.ndarray) -> dict[str, Any]:
        active_audio = pad_or_trim(aligned_full, self.active_end_samples)
        peak = float(np.max(np.abs(active_audio)))
        if peak > 1e-7:
            active_norm = (active_audio / peak).astype(np.float32, copy=False)
        else:
            active_norm = active_audio.astype(np.float32, copy=False)

        # Post-note tail RMS ratio (for detecting runaway sustains without penalizing reverb)
        act_rms = math.sqrt(float(np.mean(active_norm.astype(np.float64) ** 2)) + 1e-12)
        if (
            self.score_end_samples > self.tail_start_samples + 64
            and int(aligned_full.shape[0]) > self.tail_start_samples
            and peak > 1e-7
        ):
            tail_end = min(int(aligned_full.shape[0]), self.score_end_samples)
            tail_seg = aligned_full[self.tail_start_samples : tail_end].astype(np.float64) / peak
            tail_rms = math.sqrt(float(np.mean(tail_seg * tail_seg)) + 1e-12)
            tail_ratio = tail_rms / max(act_rms, 1e-6)
        else:
            tail_ratio = 0.0

        wav_base = torch.from_numpy(np.ascontiguousarray(active_norm, dtype=np.float32))
        n_act = int(wav_base.shape[0])

        lo_log_norms: list[torch.Tensor] = []
        hi_log_norms: list[torch.Tensor] = []
        coarse_power: torch.Tensor | None = None

        for scale_idx, (n_fft, hop_length) in enumerate(self._SCALES):
            wav = (
                torch.nn.functional.pad(wav_base, (0, n_fft - n_act))
                if n_act < n_fft
                else wav_base
            )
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

            # Independently unit-normalized sub (<250 Hz) and growl (>=250 Hz) STFTs
            lm_lo = torch.log1p(mag[self._lo_masks_t[scale_idx]])
            lm_hi = torch.log1p(mag[self._hi_masks_t[scale_idx]])
            lo_log_norms.append(lm_lo / torch.linalg.norm(lm_lo).clamp_min(1e-6))
            hi_log_norms.append(lm_hi / torch.linalg.norm(lm_hi).clamp_min(1e-6))

            if scale_idx == len(self._SCALES) - 1:
                coarse_power = power

        assert coarse_power is not None

        # Sub-band Mel (25-250 Hz), normalized to sub peak
        sub_mel = torch.matmul(self._sub_mel_basis, coarse_power)
        sub_peak = sub_mel.max().clamp_min(1e-10)
        sub_mel_db = 10.0 * torch.log10((sub_mel / sub_peak).clamp_min(1e-6))

        # Growl-band Mel (250-16k Hz), normalized to growl peak + per-frame mean-centered shape
        growl_mel = torch.matmul(self._growl_mel_basis, coarse_power)
        growl_peak = growl_mel.max().clamp_min(1e-10)
        growl_mel_db = 10.0 * torch.log10((growl_mel / growl_peak).clamp_min(1e-6))
        growl_frame_shape = growl_mel_db - growl_mel_db.mean(dim=0, keepdim=True)
        growl_mean_shape = growl_frame_shape.mean(dim=1)

        coarse_np = coarse_power.numpy()
        sub_pow_total = float(np.sum(coarse_np[self._sub_freq_mask], dtype=np.float64))
        growl_frame_power = np.sum(coarse_np[self._growl_freq_mask], axis=0, dtype=np.float64)
        growl_pow_total = float(np.sum(growl_frame_power))
        total_pow = sub_pow_total + growl_pow_total + 1e-12
        growl_ratio = growl_pow_total / total_pow
        growl_gate = float(np.clip((np.log10(growl_ratio + 1e-7) + 4.5) / 2.5, 0.0, 1.0))

        growl_frame_rms = np.sqrt(np.maximum(growl_frame_power, 0.0) + 1e-12)
        growl_frame_w = (growl_frame_rms / (float(np.max(growl_frame_rms)) + 1e-10)).astype(
            np.float32
        )

        # Within-growl 4-band balance (250-600, 600-1500, 1500-4000, 4000-16000 Hz)
        gsb = np.empty(len(self._growl_sub_slices), dtype=np.float64)
        for i, (s, e) in enumerate(self._growl_sub_slices):
            gsb[i] = float(coarse_np[s:e].sum()) if e > s else 0.0
        gsb_tot = float(np.sum(gsb))
        if gsb_tot > 1e-12:
            gsb_lin = (gsb / gsb_tot).astype(np.float32)
        else:
            gsb_lin = np.full(len(self._growl_sub_slices), 0.25, dtype=np.float32)
        gsb_log = (np.log10(gsb_lin.astype(np.float64) + 1e-4) / 4.0).astype(np.float32)

        # >250 Hz log-frequency centroid trajectory across 12 temporal bins (vocal vowel sweep)
        g_pow_frames = coarse_np[self._growl_freq_mask]
        cent_frames = (self._growl_log_freqs[:, None] * g_pow_frames).sum(axis=0) / (
            growl_frame_power + 1e-12
        )
        t_edges = np.linspace(0, cent_frames.size, self._TRAJ_BINS + 1, dtype=np.int64)
        cent_traj = np.empty(self._TRAJ_BINS, dtype=np.float32)
        for i in range(self._TRAJ_BINS):
            ts = int(t_edges[i])
            te = max(ts + 1, int(t_edges[i + 1]))
            seg_c = cent_frames[ts : min(te, cent_frames.size)]
            seg_w = growl_frame_power[ts : min(te, cent_frames.size)] + 1e-12
            cent_traj[i] = float(np.sum(seg_c * seg_w) / np.sum(seg_w)) if seg_c.size else 0.0

        # Bounded 250-4000 Hz spectral crest factor (10*log10(max/mean)) + formant shape flux
        active_g_frames = growl_frame_w >= 0.15
        if not np.any(active_g_frames):
            active_g_frames = np.ones_like(growl_frame_w, dtype=bool)
        p_form = coarse_np[self._formant_freq_mask][:, active_g_frames]
        crest_db = float(
            np.mean(
                10.0
                * np.log10(
                    (np.max(p_form, axis=0) + 1e-12) / (np.mean(p_form, axis=0) + 1e-12)
                )
            )
        )
        gfs_np = growl_frame_shape.numpy()[:, active_g_frames]
        shape_flux = (
            float(np.mean(np.abs(np.diff(gfs_np, axis=1)))) / 10.0
            if gfs_np.shape[1] > 1
            else 0.0
        )

        # Growl envelope & modulation strictly inside active hit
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

        # Active full-band temporal envelope
        env_lin, env_db = self._extract_envelope(active_norm)

        return {
            "lo_log_norms": lo_log_norms,
            "hi_log_norms": hi_log_norms,
            "sub_mel_db": sub_mel_db,
            "growl_mel_db": growl_mel_db,
            "growl_frame_shape": growl_frame_shape,
            "growl_mean_shape": growl_mean_shape,
            "growl_frame_w": torch.from_numpy(growl_frame_w),
            "growl_gate": growl_gate,
            "growl_ratio": growl_ratio,
            "gsb_lin": gsb_lin,
            "gsb_log": gsb_log,
            "cent_traj": cent_traj,
            "crest_db": crest_db,
            "shape_flux": shape_flux,
            "growl_env": g_env_norm,
            "growl_mod": growl_mod,
            "env_lin": env_lin,
            "env_db": env_db,
            "tail_ratio": tail_ratio,
        }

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
        """Compute scalar sub-ratio-invariant perceptual distance (0.0 = identical)."""
        raw = (
            candidate_audio.detach().cpu().numpy()
            if isinstance(candidate_audio, torch.Tensor)
            else np.asarray(candidate_audio)
        )
        cand_mono = to_mono_float32(raw)
        if cand_mono.size == 0 or not np.all(np.isfinite(cand_mono)):
            return _INVALID_NON_FINITE_LOSS

        cand_mono = _align_to_onset(cand_mono, self.sample_rate)
        cand_act_peak = float(np.max(np.abs(pad_or_trim(cand_mono, self.active_end_samples))))
        if cand_act_peak < 1e-7:
            return _INVALID_SILENT_LOSS

        t = self._target
        gw = self._target_growl_gate

        with torch.no_grad():
            c = self._extract_features(cand_mono)

            # 1. Sub / low-end (<250 Hz): independently normalized Mel + unit-norm STFT
            loss_sub_mel = (
                float(torch.mean(torch.abs(c["sub_mel_db"] - t["sub_mel_db"])).item()) / 60.0
            )
            n_scales = float(len(self._SCALES))
            loss_sub_sc = (
                sum(
                    float(
                        torch.linalg.norm(c["lo_log_norms"][i] - t["lo_log_norms"][i]).item()
                    )
                    for i in range(len(self._SCALES))
                )
                / n_scales
            )
            loss_sub = 0.60 * loss_sub_mel + 0.40 * loss_sub_sc

            # 2. Growl / formant timbre (>=250 Hz): 100% invariant to sub-vs-growl volume ratio
            w_f = t["growl_frame_w"].unsqueeze(0)  # (1, T)
            w_denom = float(w_f.sum().item()) * float(self._GROWL_N_MELS) + 1e-6
            loss_g_fshape = (
                float(
                    (torch.abs(c["growl_frame_shape"] - t["growl_frame_shape"]) * w_f)
                    .sum()
                    .item()
                )
                / w_denom
                / 20.0
            )
            loss_g_mshape = (
                float(torch.mean(torch.abs(c["growl_mean_shape"] - t["growl_mean_shape"])).item())
                / 20.0
            )
            loss_g_mel_abs = (
                float(torch.mean(torch.abs(c["growl_mel_db"] - t["growl_mel_db"])).item()) / 60.0
            )
            loss_g_sc = (
                sum(
                    float(
                        torch.linalg.norm(c["hi_log_norms"][i] - t["hi_log_norms"][i]).item()
                    )
                    for i in range(len(self._SCALES))
                )
                / n_scales
            )

        # Centroid sweep contour (absolute + mean-removed arc)
        loss_cent_abs = float(np.mean(np.abs(c["cent_traj"] - t["cent_traj"])))
        t_arc = t["cent_traj"] - float(np.mean(t["cent_traj"]))
        c_arc = c["cent_traj"] - float(np.mean(c["cent_traj"]))
        loss_cent_arc = float(np.mean(np.abs(c_arc - t_arc)))

        # Bounded spectral crest factor (metallic/formant resonance), shape flux, & growl sub-bands
        loss_crest = abs(float(c["crest_db"]) - float(t["crest_db"])) / 10.0
        loss_flux = abs(float(c["shape_flux"]) - float(t["shape_flux"]))
        loss_gsb = 0.5 * float(np.mean(np.abs(c["gsb_lin"] - t["gsb_lin"]))) + 0.5 * float(
            np.mean(np.abs(c["gsb_log"] - t["gsb_log"]))
        )

        # Growl envelope, modulation spectrum, and collapse guard
        loss_g_env = float(np.mean(np.abs(c["growl_env"] - t["growl_env"])))
        loss_g_mod = float(np.mean(np.abs(c["growl_mod"] - t["growl_mod"])))
        loss_g_collapse = max(0.0, gw - float(c["growl_gate"]) - 0.15)

        loss_growl = (
            0.55 * loss_g_fshape
            + 0.35 * loss_g_mshape
            + 0.30 * loss_g_mel_abs
            + 0.35 * loss_g_sc
            + 0.45 * loss_cent_abs
            + 0.55 * loss_cent_arc
            + 0.45 * loss_crest
            + 0.30 * loss_flux
            + 0.30 * loss_gsb
            + 0.40 * loss_g_env
            + 0.50 * loss_g_mod
            + 0.60 * loss_g_collapse
        )

        # 3. Full-band active envelope + forgiving sub/growl ratio guard + runaway-tail hinge
        loss_env = 0.5 * float(np.mean(np.abs(c["env_lin"] - t["env_lin"]))) + 0.5 * float(
            np.mean(np.abs(c["env_db"] - t["env_db"]))
        )
        t_gr_db = 10.0 * math.log10(float(t["growl_ratio"]) + 1e-6)
        c_gr_db = 10.0 * math.log10(float(c["growl_ratio"]) + 1e-6)
        loss_ratio = max(0.0, abs(c_gr_db - t_gr_db) - 8.0) / 20.0

        # Forgiving tail hinge: ignores ~0.25 natural reverb/release decay, penalizes sustains
        tail_diff = max(0.0, float(c["tail_ratio"]) - float(t["tail_ratio"]))
        loss_tail = 0.04 * tail_diff + 0.30 * max(0.0, tail_diff - 0.25)

        total = (
            0.40 * loss_sub
            + gw * loss_growl
            + 0.25 * loss_env
            + 0.15 * loss_ratio
            + loss_tail
        )
        return float(total) if math.isfinite(total) else _INVALID_NON_FINITE_LOSS


class ASTPerceptualSpectralDistance:
    """Hybrid perceptual distance combining pretrained AST timbre cosine + spectral anchor.

    AST (`MIT/ast-finetuned-audioset-10-10-0.4593`) drives ~75% of candidate selection
    and optimization in human-aligned perceptual timbre space (95.2% Demucs@1, 100% XP@1),
    while `MultiResolutionSpectralDistance` anchors pitch/sub, envelope, modulation,
    and runaway-tail behavior. Supports fast batched scoring (`score_batch`) for Phase 1.
    """

    def __init__(
        self,
        target_audio: np.ndarray,
        ast_embedder: Any,
        sample_rate: int = 44100,
        ast_weight: float = 12.0,
        spectral_weight: float = 0.35,
    ) -> None:
        self.sample_rate = int(sample_rate)
        self.ast_embedder = ast_embedder
        self.ast_weight = float(ast_weight)
        self.spectral_weight = float(spectral_weight)
        self.spectral = MultiResolutionSpectralDistance(
            target_audio=target_audio,
            sample_rate=self.sample_rate,
        )
        self.active_end_samples = self.spectral.active_end_samples
        self.active_duration_sec = self.spectral.active_duration_sec
        self.score_end_samples = self.spectral.score_end_samples
        raw = (
            target_audio.detach().cpu().numpy()
            if isinstance(target_audio, torch.Tensor)
            else np.asarray(target_audio)
        )
        self._target_ast: np.ndarray = np.asarray(
            self.ast_embedder.encode([to_mono_float32(raw)], sample_rate=self.sample_rate)[0],
            dtype=np.float32,
        )
        t_norm = float(np.linalg.norm(self._target_ast))
        if t_norm > 1e-8:
            self._target_ast = (self._target_ast / t_norm).astype(np.float32)

    def score(self, candidate_audio: np.ndarray) -> float:
        spec_loss = float(self.spectral.score(candidate_audio))
        if not math.isfinite(spec_loss) or spec_loss >= _INVALID_SILENT_LOSS:
            return spec_loss
        raw = (
            candidate_audio.detach().cpu().numpy()
            if isinstance(candidate_audio, torch.Tensor)
            else np.asarray(candidate_audio)
        )
        cand_ast = np.asarray(
            self.ast_embedder.encode([to_mono_float32(raw)], sample_rate=self.sample_rate)[0],
            dtype=np.float32,
        )
        c_norm = float(np.linalg.norm(cand_ast))
        if c_norm < 1e-8 or not np.all(np.isfinite(cand_ast)):
            return _INVALID_NON_FINITE_LOSS
        cos_sim = float(np.dot(cand_ast / c_norm, self._target_ast))
        ast_dist = max(0.0, 1.0 - cos_sim)
        total = self.ast_weight * ast_dist + self.spectral_weight * spec_loss
        return float(total) if math.isfinite(total) else _INVALID_NON_FINITE_LOSS

    def score_batch(self, candidate_audios: Sequence[np.ndarray]) -> list[float]:
        """Score a batch of clips using one batched AST pass (3-4x faster for Phase 1)."""
        if not candidate_audios:
            return []
        spec_losses: list[float] = [float(self.spectral.score(a)) for a in candidate_audios]
        valid_indices = [
            i
            for i, sl in enumerate(spec_losses)
            if math.isfinite(sl) and sl < _INVALID_SILENT_LOSS
        ]
        if not valid_indices:
            return spec_losses

        valid_clips = [to_mono_float32(np.asarray(candidate_audios[i])) for i in valid_indices]
        embs = np.asarray(
            self.ast_embedder.encode(valid_clips, sample_rate=self.sample_rate),
            dtype=np.float32,
        )
        out = list(spec_losses)
        for row_idx, orig_idx in enumerate(valid_indices):
            vec = embs[row_idx]
            norm = float(np.linalg.norm(vec))
            if norm < 1e-8 or not np.all(np.isfinite(vec)):
                out[orig_idx] = _INVALID_NON_FINITE_LOSS
                continue
            cos_sim = float(np.dot(vec / norm, self._target_ast))
            ast_dist = max(0.0, 1.0 - cos_sim)
            total = self.ast_weight * ast_dist + self.spectral_weight * spec_losses[orig_idx]
            out[orig_idx] = float(total) if math.isfinite(total) else _INVALID_NON_FINITE_LOSS
        return out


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


def _get_active_extra_specs(
    host: SerumHost,
    schema_params: dict[str, float] | None = None,
) -> tuple[list[ParamSpec], dict[str, float]]:
    """Return active Serum 2 extra continuous controls (Macros, Warp, Filter 1/2, LFO, FX)."""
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

    def _gate_open(spec: ParamSpec) -> bool:
        if spec.gated_by is None:
            return True
        if spec.gated_by == "filter_2_on":
            return filter2_active
        if schema_params is not None and spec.gated_by in schema_params:
            return float(schema_params[spec.gated_by]) >= 0.5
        return True

    active_cont: list[ParamSpec] = []
    values: dict[str, float] = {}
    for spec in EXTRA_REFINEMENT_SPECS:
        if not _gate_open(spec):
            continue
        if spec.vst_param_name not in live_params:
            continue
        try:
            values[spec.name] = float(host.get_param(spec))
            active_cont.append(spec)
        except Exception:
            continue
    return active_cont, values


def _get_active_extra_discrete_specs(
    host: SerumHost,
    schema_params: dict[str, float] | None = None,
) -> tuple[list[ParamSpec], dict[str, float]]:
    """Return active Serum 2 extra discrete timbre controls (`osc_b_octave`, `osc_b_semitone`, `filter_2_type`)."""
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

    active_disc: list[ParamSpec] = []
    values: dict[str, float] = {}
    for spec in EXTRA_DISCRETE_REFINEMENT_SPECS:
        if spec.gated_by == "filter_2_on" and not filter2_active:
            continue
        if (
            spec.gated_by is not None
            and spec.gated_by != "filter_2_on"
            and schema_params is not None
            and spec.gated_by in schema_params
            and float(schema_params[spec.gated_by]) < 0.5
        ):
            continue
        if spec.vst_param_name not in live_params:
            continue
        try:
            values[spec.name] = float(host.get_param(spec))
            active_disc.append(spec)
        except Exception:
            continue
    return active_disc, values


def _get_active_schema_discrete_specs(
    host: SerumHost,
    config: SynthConfig,
    params: dict[str, float],
) -> list[ParamSpec]:
    """Identify schema discrete timbre switches (`filter_type`, `osc_a_warp_mode`) active for Phase 2."""
    live_plugin_params: Any | None = None
    if (
        hasattr(host, "_plugin")
        and host._plugin is not None
        and hasattr(host._plugin, "parameters")
    ):
        live_plugin_params = host._plugin.parameters

    active: list[ParamSpec] = []
    for spec in config.categorical_params:
        if spec.name not in _SCHEMA_DISCRETE_MOVE_NAMES:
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
            elif (
                spec.vst_param_name not in live_plugin_params
                and spec.name not in live_plugin_params
            ):
                continue
        active.append(spec)
    return active


def _propose_discrete_move(
    spec: ParamSpec,
    cur_val: float,
    rng: np.random.Generator,
    is_live_vst: bool,
) -> float:
    """Propose a musical/distinct discrete timbre switch value for `spec`."""
    if spec.name == "osc_b_octave":
        choices = [v for v in _OSC_B_OCTAVE_VALUES if abs(v - cur_val) > 0.02]
        return float(rng.choice(choices or _OSC_B_OCTAVE_VALUES))
    if spec.name == "osc_b_semitone":
        choices = [v for v in _OSC_B_SEMITONE_VALUES if abs(v - cur_val) > 0.015]
        return float(rng.choice(choices or _OSC_B_SEMITONE_VALUES))
    if spec.name in ("filter_type", "filter_2_type") and is_live_vst:
        # Serum 2 exposes ~100 filter types (Lowpass, Comb, Formant, Phaser, Flanges, Reverb)
        # mapped smoothly over [0, 1]; sample across the full bank cleanly.
        for _ in range(4):
            cand = float(rng.integers(0, 48)) / 47.0
            if abs(cand - cur_val) > 0.015:
                return cand
        return float(rng.uniform(0.0, 1.0))

    n_cls = max(int(spec.num_classes or 2), 2)
    grid = [i / float(n_cls - 1) for i in range(n_cls)]
    choices = [v for v in grid if abs(v - cur_val) > 1e-3]
    return float(rng.choice(choices or grid))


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


@dataclass
class _CandidateState:
    preset_path: Path | None
    variant: str
    params: dict[str, float]
    extra_params: dict[str, float]
    loss: float
    phase1_loss: float
    valid: bool
    audio: np.ndarray
    sigma: float = 0.18
    retrieval_rank: int | None = None


def _run_es_polish(
    *,
    host: SerumHost,
    config: SynthConfig,
    scorer: Any,
    rng: np.random.Generator,
    best_params: dict[str, float],
    best_extra_params: dict[str, float],
    best_loss: float,
    best_audio: np.ndarray,
    n_steps: int,
    min_rms: float,
    midi_note: int | None,
    note_duration_sec: float,
    include_extra_controls: bool,
    enable_discrete_moves: bool = True,
    sigma: float = 0.18,
    pbar: Any | None = None,
    total_accepted_offset: int = 0,
    total_steps_offset: int = 0,
) -> tuple[dict[str, float], dict[str, float], float, np.ndarray, int, int, float]:
    """Run strictly monotone `(1+1)-ES` + coordinate + discrete timbre-switch polish."""
    schema_active_specs = _get_active_continuous_specs(host, config, best_params)
    schema_discrete_specs = (
        _get_active_schema_discrete_specs(host, config, best_params)
        if enable_discrete_moves
        else []
    )
    extra_cont_specs, live_cont_defaults = (
        _get_active_extra_specs(host, schema_params=best_params)
        if include_extra_controls
        else ([], {})
    )
    extra_disc_specs, live_disc_defaults = (
        _get_active_extra_discrete_specs(host, schema_params=best_params)
        if (include_extra_controls and enable_discrete_moves)
        else ([], {})
    )
    live_extra_defaults = {**live_cont_defaults, **live_disc_defaults}
    all_extra_specs = extra_cont_specs + extra_disc_specs
    extra_spec_by_name = {s.name: s for s in all_extra_specs}
    merged_extra = dict(live_extra_defaults)
    for k, v in best_extra_params.items():
        if k in extra_spec_by_name:
            merged_extra[k] = float(v)
    best_extra_params = merged_extra

    schema_param_names = {s.name for s in config.parameters}
    active_specs = schema_active_specs + extra_cont_specs
    active_discrete_specs = schema_discrete_specs + extra_disc_specs
    is_live_vst = bool(
        hasattr(host, "_plugin")
        and host._plugin is not None
        and hasattr(host._plugin, "parameters")
    )

    cur_params = dict(best_params)
    cur_extra = dict(best_extra_params)
    cur_loss = float(best_loss)
    cur_audio = best_audio
    accepted = 0
    steps_run = 0

    if n_steps <= 0 or (not active_specs and not active_discrete_specs):
        return cur_params, cur_extra, cur_loss, cur_audio, 0, 0, sigma

    n_active = len(active_specs)
    for step_idx in range(n_steps):
        steps_run += 1
        trial_params = dict(cur_params)
        trial_extra = dict(cur_extra)

        # Every 4th step: explore a discrete timbre switch (Filter Type, Warp Mode, FM Osc B Oct/Semi)
        do_discrete = bool(
            enable_discrete_moves
            and active_discrete_specs
            and (((step_idx + 1) % 4 == 0) or n_active == 0)
        )
        if do_discrete:
            d_spec = active_discrete_specs[int(rng.integers(0, len(active_discrete_specs)))]
            if d_spec.name in schema_param_names:
                cur_d = float(cur_params.get(d_spec.name, 0.0))
                new_d = _propose_discrete_move(d_spec, cur_d, rng, is_live_vst=is_live_vst)
                trial_params[d_spec.name] = new_d
                # Pair warp-mode swap with audible warp depth; pair filter swap with mild cutoff/res nudge
                if d_spec.name == "osc_a_warp_mode" and float(trial_params.get("osc_a_warp_val", 0.0)) < 0.15:
                    trial_params["osc_a_warp_val"] = float(rng.uniform(0.20, 0.55))
                elif d_spec.name == "filter_type":
                    for fk in ("filter_cutoff", "filter_resonance"):
                        if fk in trial_params:
                            trial_params[fk] = float(
                                np.clip(trial_params[fk] + rng.normal(0.0, 0.10), 0.0, 1.0)
                            )
            else:
                cur_d = float(cur_extra.get(d_spec.name, 0.5))
                new_d = _propose_discrete_move(d_spec, cur_d, rng, is_live_vst=is_live_vst)
                trial_extra[d_spec.name] = new_d
                if d_spec.name == "filter_2_type":
                    for fk in ("filter_2_cutoff", "filter_2_resonance"):
                        if fk in trial_extra:
                            trial_extra[fk] = float(
                                np.clip(trial_extra[fk] + rng.normal(0.0, 0.10), 0.0, 1.0)
                            )
        else:
            # Every 3rd step: targeted 1-2 knob coordinate move for resonant peaks / macros / LFO phase
            if (step_idx + 1) % 3 == 0:
                k = 1 if n_active == 1 else int(rng.choice((1, 1, 2)))
            else:
                frac = float(rng.uniform(0.20, 0.40))
                k = max(1, min(n_active, int(round(frac * n_active))))

            chosen_indices = rng.choice(n_active, size=k, replace=False)
            for idx in chosen_indices:
                spec = active_specs[int(idx)]
                lo, hi = spec.value_range
                span = hi - lo
                if spec.name in schema_param_names:
                    cur_val = float(np.clip(cur_params.get(spec.name, 0.5 * (lo + hi)), lo, hi))
                else:
                    cur_val = float(np.clip(cur_extra.get(spec.name, 0.5 * (lo + hi)), lo, hi))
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
            midi_note=midi_note,
            note_duration_sec=note_duration_sec,
        )

        if trial_valid and trial_rms >= min_rms and trial_loss < cur_loss:
            cur_params = trial_params
            cur_extra = trial_extra
            cur_loss = trial_loss
            cur_audio = trial_audio
            accepted += 1
            if not do_discrete:
                sigma = min(0.30, sigma * 1.15)
        elif not do_discrete:
            sigma = max(0.015, sigma * 0.93)

        if pbar is not None:
            pbar.update(1)
            pbar.set_postfix(
                loss=f"{cur_loss:.4f}",
                acc=f"{total_accepted_offset + accepted}/{total_steps_offset + steps_run}",
                sigma=f"{sigma:.3f}",
            )

    # Restore host state to the best accepted parameters for this finalist
    host.set_schema_params(config, cur_params)
    for ex_name, ex_val in cur_extra.items():
        host.set_param(extra_spec_by_name[ex_name], ex_val)

    return cur_params, cur_extra, cur_loss, cur_audio, accepted, steps_run, sigma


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
    ast_embedder: Any | None = None,
    ast_weight: float = 12.0,
    spectral_weight: float = 0.35,
    enable_discrete_moves: bool = True,
) -> RefinementResult:
    """Run closed-loop Serum-in-the-Loop perceptual refinement against `target_audio`.

    When `ast_embedder` is supplied, uses `ASTPerceptualSpectralDistance` (batched
    in Phase 1 for speed, AST + spectral hybrid in Phase 1b/Phase 2). Otherwise uses
    pure `MultiResolutionSpectralDistance`.
    """
    scorer: Any
    metric_name: str
    if ast_embedder is not None:
        scorer = ASTPerceptualSpectralDistance(
            target_audio=target_audio,
            ast_embedder=ast_embedder,
            sample_rate=config.audio_contract.sample_rate,
            ast_weight=ast_weight,
            spectral_weight=spectral_weight,
        )
        metric_name = "ast+spectral"
    else:
        scorer = MultiResolutionSpectralDistance(
            target_audio=target_audio,
            sample_rate=config.audio_contract.sample_rate,
        )
        metric_name = "spectral"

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

    # ------------------------------------------------------------------
    # Phase 1: Multi-Start Screening (batched when scorer provides `score_batch`)
    # ------------------------------------------------------------------
    phase1_candidates: list[_CandidateState] = []
    if candidate_presets:
        seen_paths: set[str] = set()
        # Collect rendered variants per preset so AST can score all Phase 1 renders in ONE batch
        pending_variants: list[tuple[int, Path, str, dict[str, float], np.ndarray, bool, float]] = []
        for ret_idx, raw_path in enumerate(candidate_presets, start=1):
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

            pure_audio, pure_finite, pure_rms = _render_candidate(
                host,
                config.audio_contract,
                midi_note=render_midi_note,
                note_duration_sec=matched_note_dur,
            )
            pending_variants.append(
                (ret_idx, preset_path, "pure", dict(base_params), pure_audio, pure_finite, pure_rms)
            )

            if neural_params and blend_alpha > 0.0:
                blended_params = _blend_params(config, base_params, neural_params, blend_alpha)
                host.set_schema_params(config, blended_params)
                blend_audio, blend_finite, blend_rms = _render_candidate(
                    host,
                    config.audio_contract,
                    midi_note=render_midi_note,
                    note_duration_sec=matched_note_dur,
                )
                pending_variants.append(
                    (
                        ret_idx,
                        preset_path,
                        "blended",
                        dict(blended_params),
                        blend_audio,
                        blend_finite,
                        blend_rms,
                    )
                )

        if pending_variants:
            valid_audio_indices = [
                i
                for i, item in enumerate(pending_variants)
                if item[5] and item[6] >= min_rms
            ]
            losses: list[float] = [
                (_INVALID_NON_FINITE_LOSS if not item[5] else _INVALID_SILENT_LOSS)
                for item in pending_variants
            ]
            if valid_audio_indices:
                valid_audios = [pending_variants[i][4] for i in valid_audio_indices]
                if hasattr(scorer, "score_batch"):
                    batch_scores = scorer.score_batch(valid_audios)
                else:
                    batch_scores = [float(scorer.score(a)) for a in valid_audios]
                for idx_v, sc_val in zip(valid_audio_indices, batch_scores):
                    losses[idx_v] = float(sc_val) if math.isfinite(sc_val) else _INVALID_NON_FINITE_LOSS

            best_per_preset: dict[str, _CandidateState] = {}
            for item, loss_val in zip(pending_variants, losses):
                ret_idx, p_path, variant, p_dict, audio, is_finite, rms = item
                is_valid = bool(
                    is_finite and rms >= min_rms and math.isfinite(loss_val) and loss_val < _INVALID_SILENT_LOSS
                )
                cand = _CandidateState(
                    preset_path=p_path,
                    variant=variant,
                    params=p_dict,
                    extra_params={},
                    loss=float(loss_val),
                    phase1_loss=float(loss_val),
                    valid=is_valid,
                    audio=audio,
                    retrieval_rank=ret_idx,
                )
                p_key = str(p_path)
                prev = best_per_preset.get(p_key)
                if prev is None or _is_better_candidate(cand.valid, cand.loss, prev.valid, prev.loss):
                    best_per_preset[p_key] = cand
            phase1_candidates.extend(best_per_preset.values())

    if not phase1_candidates:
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
        phase1_candidates.append(
            _CandidateState(
                preset_path=None,
                variant="initial",
                params=dict(start_params),
                extra_params={},
                loss=float(start_loss),
                phase1_loss=float(start_loss),
                valid=bool(start_valid),
                audio=start_audio,
            )
        )

    phase1_candidates.sort(key=lambda c: (not c.valid, c.loss))
    initial_loss = float(phase1_candidates[0].loss)

    total_steps = max(0, int(steps))
    steps_run = 0
    accepted_steps = 0

    pbar: Any = None
    if total_steps > 0 and show_progress and tqdm is not None:
        pbar = tqdm(
            total=total_steps,
            desc="Refining Serum preset",
            unit="step",
            leave=False,
        )

    try:
        # ------------------------------------------------------------------
        # Phase 1b: Top-3 Finalist Mini-Polish Tournament (when steps >= 30)
        # ------------------------------------------------------------------
        valid_pool = [c for c in phase1_candidates if c.valid and c.preset_path is not None]
        if total_steps >= 30 and len(valid_pool) >= 2:
            n_finalists = min(3, len(valid_pool))
            mini_steps = max(8, min(12, total_steps // (n_finalists + 3)))
            finalists = valid_pool[:n_finalists]

            for finalist in finalists:
                assert finalist.preset_path is not None
                host.load_preset(finalist.preset_path)
                host.set_schema_params(config, finalist.params)
                (
                    f_params,
                    f_extra,
                    f_loss,
                    f_audio,
                    f_acc,
                    f_steps,
                    f_sigma,
                ) = _run_es_polish(
                    host=host,
                    config=config,
                    scorer=scorer,
                    rng=rng,
                    best_params=finalist.params,
                    best_extra_params=finalist.extra_params,
                    best_loss=finalist.loss,
                    best_audio=finalist.audio,
                    n_steps=mini_steps,
                    min_rms=min_rms,
                    midi_note=render_midi_note,
                    note_duration_sec=matched_note_dur,
                    include_extra_controls=include_extra_controls,
                    enable_discrete_moves=enable_discrete_moves,
                    sigma=finalist.sigma,
                    pbar=pbar,
                    total_accepted_offset=accepted_steps,
                    total_steps_offset=steps_run,
                )
                finalist.params = f_params
                finalist.extra_params = f_extra
                finalist.loss = f_loss
                finalist.audio = f_audio
                finalist.sigma = f_sigma
                accepted_steps += f_acc
                steps_run += f_steps

            # Re-rank polished finalists strictly by post-warmup loss
            finalists.sort(key=lambda c: (not c.valid, c.loss))
            winner = finalists[0]
            remaining_pool = finalists[1:] + [
                c for c in phase1_candidates if c not in finalists
            ]
        else:
            winner = phase1_candidates[0]
            remaining_pool = phase1_candidates[1:]

        # ------------------------------------------------------------------
        # Phase 2: Deep Polish on the Winning Finalist
        # ------------------------------------------------------------------
        if winner.preset_path is not None:
            host.load_preset(winner.preset_path)
        host.set_schema_params(config, winner.params)
        if include_extra_controls and winner.extra_params:
            ex_c, _ = _get_active_extra_specs(host, schema_params=winner.params)
            ex_d, _ = (
                _get_active_extra_discrete_specs(host, schema_params=winner.params)
                if enable_discrete_moves
                else ([], {})
            )
            ex_by_name_w = {s.name: s for s in (ex_c + ex_d)}
            for ex_name, ex_val in winner.extra_params.items():
                if ex_name in ex_by_name_w:
                    host.set_param(ex_by_name_w[ex_name], ex_val)

        remaining_steps = max(0, total_steps - steps_run)
        if remaining_steps > 0:
            (
                w_params,
                w_extra,
                w_loss,
                w_audio,
                w_acc,
                w_steps,
                w_sigma,
            ) = _run_es_polish(
                host=host,
                config=config,
                scorer=scorer,
                rng=rng,
                best_params=winner.params,
                best_extra_params=winner.extra_params,
                best_loss=winner.loss,
                best_audio=winner.audio,
                n_steps=remaining_steps,
                min_rms=min_rms,
                midi_note=render_midi_note,
                note_duration_sec=matched_note_dur,
                include_extra_controls=include_extra_controls,
                enable_discrete_moves=enable_discrete_moves,
                sigma=winner.sigma,
                pbar=pbar,
                total_accepted_offset=accepted_steps,
                total_steps_offset=steps_run,
            )
            winner.params = w_params
            winner.extra_params = w_extra
            winner.loss = w_loss
            winner.audio = w_audio
            winner.sigma = w_sigma
            accepted_steps += w_acc
            steps_run += w_steps
        elif include_extra_controls and not winner.extra_params:
            _, c_vals = _get_active_extra_specs(host, schema_params=winner.params)
            _, d_vals = (
                _get_active_extra_discrete_specs(host, schema_params=winner.params)
                if enable_discrete_moves
                else ([], {})
            )
            winner.extra_params = {**c_vals, **d_vals}
    finally:
        if pbar is not None:
            pbar.close()

    final_loss = float(winner.loss)
    improvement_pct = 100.0 * (initial_loss - final_loss) / max(initial_loss, 1e-8)

    ranked_all = [winner] + remaining_pool
    phase1_rankings: list[dict[str, Any]] = []
    for c in ranked_all[:6]:
        if c.preset_path is None:
            continue
        entry: dict[str, Any] = {
            "preset_path": str(c.preset_path),
            "retrieval_rank": c.retrieval_rank,
            "variant": c.variant,
            "phase1_loss": round(float(c.phase1_loss), 6),
            "final_loss": round(float(c.loss), 6),
        }
        phase1_rankings.append(entry)

    runner_up_audios: list[tuple[Path, float, np.ndarray]] = [
        (c.preset_path, float(c.loss), c.audio)
        for c in remaining_pool
        if c.preset_path is not None and c.valid and c.audio.size > 0
    ][:2]

    return RefinementResult(
        best_params=winner.params,
        best_preset_path=winner.preset_path,
        initial_loss=initial_loss,
        final_loss=final_loss,
        improvement_pct=float(improvement_pct),
        steps_run=steps_run,
        accepted_steps=accepted_steps,
        best_audio=winner.audio,
        extra_params=winner.extra_params,
        render_midi_note=render_midi_note,
        render_note_duration_sec=matched_note_dur,
        phase1_rankings=phase1_rankings,
        runner_up_audios=runner_up_audios,
        metric_name=metric_name,
    )
