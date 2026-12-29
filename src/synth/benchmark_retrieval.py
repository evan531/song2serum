"""Controlled Ground-Truth Benchmark & Perceptual Representation Showdown.

Isolates Stage 1 (Demucs degradation) vs Stage 3 (Retrieval Embedder) vs Stage 4
(Preset Coverage) on a stratified bank of real human-designed Serum 2 presets:

1. Phase 1 (Render & Cache ONCE via local `Serum2.vst3` -> `data/benchmark_cache/bank.npz`):
   - Selects ~64 real `.SerumPreset` files across 8 labeled timbre families
     (`dubstep_growl`, `riddim_bass`, `tearout_bass`, `heavy_sustain`, `reese`,
      `sub_808`, `analog_acid`, `distractor_nonbass`).
   - Renders each preset at G#1 (MIDI 32) and C2 (MIDI 36).
   - Generates held-out mutated-knob renders (4 knobs nudged +-0.12) and simulated
     Demucs `bass_full` degraded stress queries (-18 dB low-mid notch, -8 dB growl
     ratio drop, high-mid bleed, 0.62s slice).
2. Phase 2 (Perceptual Encoder Showdown — pure Python, runs on cached bank):
   - Compares `acoustic_v2`, `growl_mfcc`, `encodec_24k`, `encodec_growl_hp`,
     `ast_audioset`, `ast_growl_hp`, and `wavlm_base` across:
       * Leave-one-out timbre-family accuracy (Fam@1 / Fam@3)
       * Held-out mutated-knob exact preset recall (Mut@1 / Mut@5)
       * Simulated Demucs full-mix exact preset recall (Dmc@1 / Dmc@5)
       * Cross-pitch exact preset recall (G#1 -> C2, XPitch@1)
       * Non-bass distractor false-positive rate (DistFP%)
   - Queries a real target WAV (e.g. `outputs/full_mix_v4_multipitch_input_oneshot.wav`),
     prints each encoder's Top-5 real preset matches, and exports Top-1 WAVs to
     `outputs/benchmark_compare/` for direct A/B listening.

CLI usage (local Windows with Serum2.vst3):
    python -m src.synth.benchmark_retrieval `
      --catalog data/expanded_presets/catalog.json `
      --target-wav outputs/full_mix_v4_multipitch_input_oneshot.wav
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
from scipy.fftpack import dct
from scipy.signal import butter, sosfiltfilt

from src.audio.normalize import pad_or_trim, peak_normalize, resample_audio, to_mono_float32
from src.config import DEFAULT_CONFIG_PATH, EnvSettings, SynthConfig
from src.model.acoustic_encoder import (
    AcousticAudioEmbedder,
    _align_to_onset,
    _block_normalize,
    compute_modulation_descriptor,
)
from src.model.encoder import build_mel_filterbank
from src.synth.host import SerumHost, SynthBackend


# ---------------------------------------------------------------------------
# Safe Transformers Import Guard (works around local torch/torchvision mismatch)
# ---------------------------------------------------------------------------


def _ensure_transformers_audio_safe() -> None:
    """Block broken `torchvision` binaries before importing audio-only `transformers` models."""
    if "torchvision" in sys.modules:
        return
    try:
        import torchvision  # noqa: F401
    except Exception:
        # Audio-only models (EnCodec, AST, WavLM) do not use torchvision ops, but
        # transformers' modeling_utils imports image_utils unless torchvision is absent.
        sys.modules["torchvision"] = None  # type: ignore[assignment]
        for k in list(sys.modules):
            if k.startswith("torchvision."):
                sys.modules.pop(k, None)


# ---------------------------------------------------------------------------
# DSP Helpers: Active Window, High-Pass Growl Isolation, & Demucs Stress Sim
# ---------------------------------------------------------------------------


def _detect_active_samples(aligned: np.ndarray, sr: int, min_sec: float = 0.25, max_sec: float = 1.6) -> int:
    n = int(aligned.shape[0])
    min_s = min(int(round(min_sec * sr)), n)
    max_s = min(int(round(max_sec * sr)), n)
    fl = min(1024, n)
    fh = max(1, min(256, fl // 4))
    if n < fl or fl <= 0:
        return max(1, max_s)
    n_frames = 1 + (n - fl) // fh
    st = aligned.strides[0]
    frames = np.lib.stride_tricks.as_strided(aligned, shape=(n_frames, fl), strides=(fh * st, st))
    en = np.mean(frames * frames, axis=1, dtype=np.float64) + 1e-12
    mx = float(np.max(en))
    if mx <= 1e-11:
        return max(1, max_s)
    db = 10.0 * np.log10(en / mx)
    act = np.flatnonzero(db >= -28.0)
    raw_end = max_s if act.size == 0 else (int(act[-1]) + 1) * fh
    return max(1, int(np.clip(raw_end, min_s, max_s)))


def isolate_growl_band(audio: np.ndarray, sr: int = 44100, hp_hz: float = 220.0) -> np.ndarray:
    """Onset-align, high-pass above `hp_hz`, and peak-normalize active growl layer."""
    mono = _align_to_onset(to_mono_float32(audio), sr)
    sos = butter(4, hp_hz / (0.5 * sr), btype="high", output="sos")
    hp = sosfiltfilt(sos, mono).astype(np.float32)
    act_n = _detect_active_samples(mono, sr)
    hp_act = hp[:act_n]
    peak = float(np.max(np.abs(hp_act)))
    if peak > 1e-3:
        hp = (hp / peak * 0.99).astype(np.float32)
    else:
        return np.zeros_like(mono, dtype=np.float32)
    # Keep active region clean and zero-pad to original length
    out = np.zeros_like(mono, dtype=np.float32)
    out[:act_n] = hp[:act_n]
    return out


def simulate_demucs_bass_full(
    clean_audio: np.ndarray,
    sr: int = 44100,
    seed: int = 0,
    slice_sec: float = 0.62,
) -> np.ndarray:
    """Simulate realistic `htdemucs` `bass_full` stem degradation + Stage 2 slicing.

    Reproduces the exact full-mix artifacts measured on real EDM drops:
      - Strong sub (<120 Hz) preserved from Demucs `bass` stem
      - Deep low-mid crossover notch (120-240 Hz)
      - Growl layer (>220 Hz) attenuated by ~8 dB relative to sub
      - Subtle -24 dB 2-6 kHz percussion/synth bleed
      - Hard 0.62s hit slice with 20 ms fade-out + zero-padding to 2.0s
    """
    rng = np.random.default_rng(int(seed))
    mono = _align_to_onset(to_mono_float32(clean_audio), sr)

    sos_lp = butter(4, 120.0 / (0.5 * sr), btype="low", output="sos")
    sos_hp = butter(4, 240.0 / (0.5 * sr), btype="high", output="sos")
    sub_part = sosfiltfilt(sos_lp, mono).astype(np.float32)
    growl_part = sosfiltfilt(sos_hp, mono).astype(np.float32)

    # Attenuate growl relative to sub by 7-9 dB (Demucs `bass_full` bias)
    atten = float(10.0 ** (-rng.uniform(7.0, 9.0) / 20.0))
    mixed = sub_part + atten * growl_part

    # Add subtle band-limited 2-6 kHz hi-hat/mix bleed (-25 dB relative to signal RMS)
    sig_rms = float(np.sqrt(np.mean(mixed.astype(np.float64) ** 2)) + 1e-8)
    noise = rng.standard_normal(mono.shape[0]).astype(np.float32)
    sos_bp = butter(3, [2000.0 / (0.5 * sr), 6000.0 / (0.5 * sr)], btype="band", output="sos")
    bleed = sosfiltfilt(sos_bp, noise).astype(np.float32)
    bleed_rms = float(np.sqrt(np.mean(bleed.astype(np.float64) ** 2)) + 1e-8)
    mixed = mixed + bleed * (sig_rms / bleed_rms) * float(10.0 ** (-24.0 / 20.0))

    # Hard slice to `slice_sec` with 20 ms cosine fade-out + zero-pad to original length
    slice_n = min(mono.shape[0], int(round(slice_sec * sr)))
    fade_n = min(int(round(0.020 * sr)), slice_n // 4)
    sliced = mixed[:slice_n].copy()
    if fade_n > 1:
        fade = 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, fade_n, dtype=np.float32)))
        sliced[-fade_n:] *= fade
    out = pad_or_trim(sliced, mono.shape[0])
    out, _ = peak_normalize(out, target_peak=0.99)
    return out


# ---------------------------------------------------------------------------
# Stratified Preset Selection from Catalog
# ---------------------------------------------------------------------------


_GROWL_PRIORITY_NAMES = (
    "Avant - S2 - BASS - STANDARD GROWL.SerumPreset",
    "BS - Formant Growl.SerumPreset",
    "Avant - S2 - BASS - MODERN YOY.SerumPreset",
    "Avant - S2 - BASS - YOYISH.SerumPreset",
    "Avant - S2 - SUS - YOY SUSTAIN.SerumPreset",
    "Avant - S2 - BASS - WOMP 1.SerumPreset",
    "BA - Growler.SerumPreset",
    "BA - TalkBass.SerumPreset",
    "BA - PZ Formant Filter.SerumPreset",
    "Clicky yoi - Bass.SerumPreset",
    "Avant - S2 - BASS - WONK AGGRO.SerumPreset",
    "Avant - S2 - BASS - YOYIYIYI.SerumPreset",
)

_RIDDIM_PRIORITY_NAMES = (
    "Avant - S2 - BASS - RIDDIM BANGER.SerumPreset",
    "Avant - S2 - BASS - RIDDIM RESONANT.SerumPreset",
    "Avant - S2 - BASS - TRENCH BOSS.SerumPreset",
    "Avant - S2 - BASS - TRENCH HOLE 2.SerumPreset",
    "Avant - S2 - BASS - PLAYFUL COMB3.SerumPreset",
    "BS - Not Just a Phaze 3.SerumPreset",
    "BS - Newbie.SerumPreset",
    "BS - TWIZTD IRON.SerumPreset",
    "BS - Artificial.SerumPreset",
    "BS - Swagga.SerumPreset",
)

_DISTRACTOR_PRIORITY_NAMES = (
    "HV - Whomever.SerumPreset",
    "LD - Soul Swagger.SerumPreset",
    "PL - Magic Phase.SerumPreset",
    "LD - Slide.SerumPreset",
)


def classify_preset_family(path: Path) -> str:
    """Assign a human-readable timbre family label from folder/filename conventions."""
    s = str(path).lower()
    name = path.name.lower()
    if any(k in name for k in ("growl", "yoy", "yoi", "formant", "talkbass", "womp", "wub", "wobble")):
        return "dubstep_growl"
    if "\\factory\\hoover\\" in s or "\\factory\\lead\\" in s or "\\factory\\pluck\\" in s or "\\factory\\synth\\" in s:
        return "distractor_nonbass"
    if "\\reese\\" in s or "reese" in name:
        return "reese"
    if "\\subs\\" in s or "\\bass\\sub\\" in s or "\\bass\\808\\" in s or name.startswith("sub "):
        return "sub_808"
    if "\\sustains\\" in s or "sustain" in name or "\\sus - " in s or " - sus - " in name:
        return "heavy_sustain"
    if "\\tearout\\" in s:
        return "tearout_bass"
    if "\\riddim\\" in s or "aweminus" in s:
        return "riddim_bass"
    if "\\dubstep\\" in s or "140 & uk dubstep" in s:
        return "dubstep_growl"
    if "\\retro analog\\" in s or "\\acid\\" in s or "\\electric\\" in s:
        return "analog_acid"
    return "other_bass"


def select_stratified_bank(catalog_path: Path) -> list[tuple[Path, str]]:
    """Deterministically select ~64 real `.SerumPreset` files across 8 timbre families."""
    cat = json.loads(Path(catalog_path).read_text(encoding="utf-8"))
    real_paths = [
        Path(p)
        for p in list(cat.get("real_bass_presets", [])) + list(cat.get("bass_capable_synth_presets", []))
        if not Path(p).name.upper().startswith("HYB_")
    ]
    by_name = {p.name: p for p in real_paths}
    by_family: dict[str, list[Path]] = defaultdict(list)
    for p in real_paths:
        by_family[classify_preset_family(p)].append(p)
    for fam in by_family:
        by_family[fam].sort(key=lambda x: str(x))

    quotas: list[tuple[str, int, tuple[str, ...]]] = [
        ("dubstep_growl", 10, _GROWL_PRIORITY_NAMES),
        ("riddim_bass", 10, _RIDDIM_PRIORITY_NAMES),
        ("tearout_bass", 8, ()),
        ("heavy_sustain", 8, ()),
        ("reese", 8, ()),
        ("sub_808", 8, ()),
        ("analog_acid", 6, ()),
        ("distractor_nonbass", 6, _DISTRACTOR_PRIORITY_NAMES),
    ]

    selected: list[tuple[Path, str]] = []
    used: set[str] = set()
    for fam, target_n, prio in quotas:
        picked: list[Path] = []
        for pname in prio:
            if len(picked) >= target_n:
                break
            p = by_name.get(pname)
            if p is not None and str(p) not in used and p.exists():
                picked.append(p)
                used.add(str(p))
        pool = [p for p in by_family.get(fam, []) if str(p) not in used and p.exists()]
        if pool and len(picked) < target_n:
            need = target_n - len(picked)
            idxs = np.linspace(0, len(pool) - 1, min(need, len(pool)), dtype=int)
            for idx in idxs:
                p = pool[int(idx)]
                if str(p) not in used:
                    picked.append(p)
                    used.add(str(p))
        for p in picked:
            selected.append((p, fam))

    return selected


# ---------------------------------------------------------------------------
# Phase 1: Render & Cache Bank via Serum 2
# ---------------------------------------------------------------------------


def render_and_cache_bank(
    catalog_path: Path,
    cache_path: Path,
    config_path: Path = DEFAULT_CONFIG_PATH,
    vst_path: Path | None = None,
    plugin_name: str | None = None,
    backend: SynthBackend = "pedalboard",
    midi_notes: tuple[int, int] = (32, 36),
    seed: int = 42,
) -> Path:
    """Render stratified real presets + held-out mutated/Demucs queries into a single `.npz`."""
    env = EnvSettings.from_env()
    cfg = SynthConfig.from_json(config_path)
    sr = cfg.audio_contract.sample_rate
    contract = cfg.audio_contract

    selected = select_stratified_bank(catalog_path)
    if not selected:
        raise FileNotFoundError(f"No existing real presets found from catalog '{catalog_path}'.")

    host = SerumHost(
        vst_path=vst_path or env.serum_vst_path,
        sample_rate=sr,
        backend=backend,
        plugin_name=plugin_name or env.serum_plugin_name,
    )

    rng = np.random.default_rng(int(seed))
    mutate_candidates = [
        s for s in cfg.continuous_params
        if s.name in {
            "filter_cutoff",
            "filter_resonance",
            "osc_a_wt_pos",
            "osc_a_warp_val",
            "env1_decay",
            "lfo1_rate",
        }
    ]

    kept_paths: list[str] = []
    kept_families: list[str] = []
    bank_m0_pcm: list[np.ndarray] = []  # MIDI 32 (G#1)
    bank_m1_pcm: list[np.ndarray] = []  # MIDI 36 (C2)

    mut_indices: list[int] = []
    mut_pcm: list[np.ndarray] = []
    dmc_indices: list[int] = []
    dmc_pcm: list[np.ndarray] = []

    fam_query_count: dict[str, int] = defaultdict(int)
    t0 = time.perf_counter()
    print(f"Rendering {len(selected)} real presets at MIDI {midi_notes} into '{cache_path}'...")

    for idx_i, (p_path, fam) in enumerate(selected, start=1):
        try:
            if not host.load_preset(p_path):
                continue
        except Exception:
            continue

        a0 = host.render_note(contract=contract, midi_note=midi_notes[0], normalize=False)
        a1 = host.render_note(contract=contract, midi_note=midi_notes[1], normalize=False)
        if not (np.all(np.isfinite(a0)) and np.all(np.isfinite(a1))):
            continue
        rms0 = float(np.sqrt(np.mean(a0.astype(np.float64) ** 2)))
        rms1 = float(np.sqrt(np.mean(a1.astype(np.float64) ** 2)))
        if rms0 < 1e-4 or rms1 < 1e-4:
            continue

        a0_n, _ = peak_normalize(a0, target_peak=0.99)
        a1_n, _ = peak_normalize(a1, target_peak=0.99)
        bank_idx = len(kept_paths)
        kept_paths.append(str(p_path))
        kept_families.append(fam)
        bank_m0_pcm.append(np.clip(np.round(a0_n * 32767.0), -32768, 32767).astype(np.int16))
        bank_m1_pcm.append(np.clip(np.round(a1_n * 32767.0), -32768, 32767).astype(np.int16))

        # Generate held-out mutated-knob & Demucs-degraded queries for up to 3 presets per bass family
        if fam != "distractor_nonbass" and fam_query_count[fam] < 3:
            fam_query_count[fam] += 1
            # 1. Demucs-degraded query from clean G#1 render
            dmc = simulate_demucs_bass_full(a0_n, sr=sr, seed=seed + bank_idx)
            dmc_indices.append(bank_idx)
            dmc_pcm.append(np.clip(np.round(dmc * 32767.0), -32768, 32767).astype(np.int16))

            # 2. Mutated-knob clean query (nudge 3-4 continuous knobs by +-0.10..0.15)
            try:
                base_params = host.get_schema_params(cfg)
                mut_params = dict(base_params)
                chosen = rng.choice(
                    len(mutate_candidates),
                    size=min(4, len(mutate_candidates)),
                    replace=False,
                )
                for ci in chosen:
                    spec = mutate_candidates[int(ci)]
                    cur = float(mut_params.get(spec.name, 0.5))
                    sign = float(rng.choice((-1.0, 1.0)))
                    delta = sign * float(rng.uniform(0.08, 0.15))
                    lo, hi = spec.value_range
                    mut_params[spec.name] = float(np.clip(cur + delta, lo, hi))
                host.set_schema_params(cfg, mut_params)
                a_mut = host.render_note(contract=contract, midi_note=midi_notes[0], normalize=False)
                if np.all(np.isfinite(a_mut)) and float(np.sqrt(np.mean(a_mut.astype(np.float64) ** 2))) >= 1e-4:
                    a_mut_n, _ = peak_normalize(a_mut, target_peak=0.99)
                    mut_indices.append(bank_idx)
                    mut_pcm.append(np.clip(np.round(a_mut_n * 32767.0), -32768, 32767).astype(np.int16))
            except Exception:
                pass

        if idx_i % 16 == 0 or idx_i == len(selected):
            print(f"  Rendered {idx_i}/{len(selected)} ({len(kept_paths)} valid, {time.perf_counter() - t0:.1f}s)")

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "sample_rate": sr,
        "midi_notes": list(midi_notes),
        "preset_paths": kept_paths,
        "families": kept_families,
    }
    with cache_path.open("wb") as fh:
        np.savez_compressed(
            fh,
            bank_m0_pcm=np.stack(bank_m0_pcm, axis=0),
            bank_m1_pcm=np.stack(bank_m1_pcm, axis=0),
            mut_indices=np.asarray(mut_indices, dtype=np.int32),
            mut_pcm=np.stack(mut_pcm, axis=0) if mut_pcm else np.empty((0, contract.num_samples), dtype=np.int16),
            dmc_indices=np.asarray(dmc_indices, dtype=np.int32),
            dmc_pcm=np.stack(dmc_pcm, axis=0) if dmc_pcm else np.empty((0, contract.num_samples), dtype=np.int16),
            meta_json=np.array(json.dumps(meta), dtype=np.str_),
        )
    print(
        f"Saved benchmark cache ({len(kept_paths)} presets, {len(mut_indices)} mutated queries, "
        f"{len(dmc_indices)} Demucs queries) to '{cache_path}' in {time.perf_counter() - t0:.1f}s."
    )
    return cache_path


# ---------------------------------------------------------------------------
# Phase 2: Perceptual Encoders
# ---------------------------------------------------------------------------


def _l2_rows(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return (arr / np.maximum(norms, 1e-8)).astype(np.float32)


class GrowlMFCCEmbedder:
    """Pure-DSP tilt-invariant >250 Hz MFCC + delta-MFCC + crest + modulation embedder."""

    def __init__(self, sample_rate: int = 44100) -> None:
        self.sr = int(sample_rate)
        self.n_fft = 2048
        self.hop = 512
        self.win = torch.hann_window(self.n_fft, dtype=torch.float32)
        self.mel_g = build_mel_filterbank(self.sr, self.n_fft, 48, 250.0, min(16000.0, self.sr / 2.0))
        freqs = np.linspace(0.0, self.sr / 2.0, self.n_fft // 2 + 1)
        self.growl_mask = (freqs >= 250.0) & (freqs <= 16000.0)
        self.formant_mask = (freqs >= 250.0) & (freqs <= 4000.0)

    def _encode_one(self, wav: np.ndarray) -> np.ndarray:
        mono = _align_to_onset(to_mono_float32(wav), self.sr)
        act_n = _detect_active_samples(mono, self.sr)
        act = mono[:act_n]
        peak = float(np.max(np.abs(act)))
        if peak > 1e-7:
            act = (act / peak).astype(np.float32)

        w_t = torch.from_numpy(act)
        if w_t.shape[0] < self.n_fft:
            w_t = torch.nn.functional.pad(w_t, (0, self.n_fft - w_t.shape[0]))
        stft = torch.stft(w_t, self.n_fft, self.hop, self.n_fft, self.win, center=True, return_complex=True)
        power = stft.real.pow(2) + stft.imag.pow(2)
        gm = torch.matmul(self.mel_g, power).numpy()
        gm_db = 10.0 * np.log10(np.maximum(gm / (float(np.max(gm)) + 1e-10), 1e-6))

        # MFCCs 1..20 (C0 dropped = volume-invariant; C1..C20 separate vowel formants from tilt!)
        mfcc = dct(gm_db, type=2, axis=0, norm="ortho")[1:21]  # (20, T)
        # Mild cepstral liftering to de-emphasize C1 broad slope and emphasize F1/F2/F3 formants!
        k = np.arange(1, 21, dtype=np.float32)[:, None]
        lifter = (1.0 + 0.5 * 10.0 * np.sin(np.pi * k / 20.0)) / 6.0
        lifter[0] *= 0.45  # de-weight broad tilt (C1)
        mfcc_l = mfcc * lifter

        t_len = mfcc_l.shape[1]
        mid = max(1, t_len // 2)
        m_mean = np.mean(mfcc_l, axis=1)
        m_std = np.std(mfcc_l, axis=1)
        m_early = np.mean(mfcc_l[:, :mid], axis=1)
        m_late = np.mean(mfcc_l[:, mid:], axis=1)
        d_mfcc = np.diff(mfcc_l, axis=1) if t_len > 1 else np.zeros_like(mfcc_l)
        dm_mean = np.mean(d_mfcc, axis=1)
        dm_std = np.std(d_mfcc, axis=1)

        cp = power.numpy()
        g_rms = np.sqrt(np.maximum(np.sum(cp[self.growl_mask], axis=0), 0.0) + 1e-12)
        g_mod = compute_modulation_descriptor(g_rms, frame_rate_hz=self.sr / float(self.hop))

        pf = cp[self.formant_mask]
        crest = float(np.mean(10.0 * np.log10((np.max(pf, axis=0) + 1e-12) / (np.mean(pf, axis=0) + 1e-12)))) / 20.0
        feat = np.concatenate(
            [
                _block_normalize(m_mean, 2.0),
                _block_normalize(m_std, 1.1),
                _block_normalize(m_early, 1.3),
                _block_normalize(m_late, 1.3),
                _block_normalize(dm_mean, 1.0),
                _block_normalize(dm_std, 0.9),
                _block_normalize(g_mod, 1.4),
                np.array([crest * 0.6], dtype=np.float32),
            ]
        )
        return feat / max(float(np.linalg.norm(feat)), 1e-8)

    def encode(self, audios: list[np.ndarray], sample_rate: int = 44100) -> np.ndarray:
        return _l2_rows(np.stack([self._encode_one(a) for a in audios], axis=0))


class EnCodecEmbedder:
    """Pretrained `facebook/encodec_24khz` continuous encoder latent embedder."""

    def __init__(
        self,
        model_id: str = "facebook/encodec_24khz",
        highpass_growl: bool = False,
        shared_model: Any | None = None,
    ) -> None:
        self.highpass_growl = highpass_growl
        if shared_model is not None:
            self.model = shared_model
        else:
            _ensure_transformers_audio_safe()
            from transformers import EncodecModel

            self.model = EncodecModel.from_pretrained(model_id)
            self.model.eval()
        self.target_sr = int(self.model.config.sampling_rate)

    def encode(self, audios: list[np.ndarray], sample_rate: int = 44100) -> np.ndarray:
        rows: list[np.ndarray] = []
        with torch.no_grad():
            for a in audios:
                clip = isolate_growl_band(a, sample_rate) if self.highpass_growl else _align_to_onset(to_mono_float32(a), sample_rate)
                act_n = _detect_active_samples(to_mono_float32(a), sample_rate)
                clip = clip[:act_n]
                peak = float(np.max(np.abs(clip)))
                if peak > 1e-6:
                    clip = (clip / peak * 0.95).astype(np.float32)
                clip_rs = resample_audio(clip, sample_rate, self.target_sr)
                # Ensure >= 0.25s for conv receptive field
                min_len = int(0.25 * self.target_sr)
                if clip_rs.shape[0] < min_len:
                    clip_rs = pad_or_trim(clip_rs, min_len)
                x = torch.from_numpy(clip_rs).unsqueeze(0).unsqueeze(0)  # (1, 1, T)
                lat = self.model.encoder(x)[0].cpu().numpy()  # (128, T')
                t_len = lat.shape[1]
                mid = max(1, t_len // 2)
                vec = np.concatenate(
                    [
                        np.mean(lat, axis=1),
                        np.std(lat, axis=1),
                        np.mean(lat[:, :mid], axis=1),
                        np.mean(lat[:, mid:], axis=1),
                    ],
                    axis=0,
                )
                rows.append(vec.astype(np.float32))
        return _l2_rows(np.stack(rows, axis=0))


class ASTEmbedder:
    """Pretrained `MIT/ast-finetuned-audioset-10-10-0.4593` Audio Spectrogram Transformer."""

    def __init__(
        self,
        model_id: str = "MIT/ast-finetuned-audioset-10-10-0.4593",
        highpass_growl: bool = False,
        shared_bundle: tuple[Any, Any] | None = None,
    ) -> None:
        self.highpass_growl = highpass_growl
        if shared_bundle is not None:
            self.fe, self.model = shared_bundle
        else:
            _ensure_transformers_audio_safe()
            from transformers import ASTFeatureExtractor, ASTModel

            self.fe = ASTFeatureExtractor.from_pretrained(model_id)
            self.model = ASTModel.from_pretrained(model_id)
            self.model.eval()
        self.target_sr = int(self.fe.sampling_rate)

    def encode(self, audios: list[np.ndarray], sample_rate: int = 44100) -> np.ndarray:
        rows: list[np.ndarray] = []
        with torch.no_grad():
            for a in audios:
                clip = isolate_growl_band(a, sample_rate) if self.highpass_growl else _align_to_onset(to_mono_float32(a), sample_rate)
                act_n = _detect_active_samples(to_mono_float32(a), sample_rate)
                clip = clip[:act_n]
                peak = float(np.max(np.abs(clip)))
                if peak > 1e-6:
                    clip = (clip / peak * 0.95).astype(np.float32)
                clip_rs = resample_audio(clip, sample_rate, self.target_sr)
                inp = self.fe(clip_rs, sampling_rate=self.target_sr, return_tensors="pt")
                out = self.model(**inp, output_hidden_states=True)
                # Blend pooler + mean of last 2 hidden layers for fine timbre + semantics
                h_last = out.hidden_states[-1][0].mean(dim=0)
                h_prev = out.hidden_states[-2][0].mean(dim=0)
                vec = torch.cat([h_last, h_prev], dim=0).cpu().numpy()
                rows.append(vec.astype(np.float32))
        return _l2_rows(np.stack(rows, axis=0))


class WavLMEmbedder:
    """Pretrained `microsoft/wavlm-base-plus` multi-layer acoustic/formant embedder."""

    def __init__(
        self,
        model_id: str = "microsoft/wavlm-base-plus",
        highpass_growl: bool = True,
    ) -> None:
        _ensure_transformers_audio_safe()
        from transformers import Wav2Vec2FeatureExtractor, WavLMModel

        self.highpass_growl = highpass_growl
        self.fe = Wav2Vec2FeatureExtractor.from_pretrained(model_id)
        self.model = WavLMModel.from_pretrained(model_id)
        self.model.eval()
        self.target_sr = int(self.fe.sampling_rate)

    def encode(self, audios: list[np.ndarray], sample_rate: int = 44100) -> np.ndarray:
        rows: list[np.ndarray] = []
        with torch.no_grad():
            for a in audios:
                clip = isolate_growl_band(a, sample_rate) if self.highpass_growl else _align_to_onset(to_mono_float32(a), sample_rate)
                act_n = _detect_active_samples(to_mono_float32(a), sample_rate)
                clip = clip[:act_n]
                peak = float(np.max(np.abs(clip)))
                if peak > 1e-6:
                    clip = (clip / peak * 0.95).astype(np.float32)
                clip_rs = resample_audio(clip, sample_rate, self.target_sr)
                inp = self.fe(clip_rs, sampling_rate=self.target_sr, return_tensors="pt")
                out = self.model(**inp, output_hidden_states=True)
                # Acoustic/formant layers (4, 6, 8) capture vocal timbre best in WavLM
                hs = [out.hidden_states[li][0] for li in (4, 6, 8)]
                stacked = torch.stack(hs, dim=0).mean(dim=0)  # (T', 768)
                vec = torch.cat([stacked.mean(dim=0), stacked.std(dim=0)], dim=0).cpu().numpy()
                rows.append(vec.astype(np.float32))
        return _l2_rows(np.stack(rows, axis=0))


# ---------------------------------------------------------------------------
# Evaluation Metrics & Runner
# ---------------------------------------------------------------------------


@dataclass
class EncoderScorecard:
    name: str
    dim: int
    ms_per_clip: float
    family_top1: float
    family_top3: float
    mutated_top1: float
    mutated_top5: float
    demucs_top1: float
    demucs_top5: float
    xpitch_top1: float
    distractor_fp_rate: float
    target_top5: list[dict[str, Any]]


def evaluate_encoder(
    name: str,
    encoder: Any,
    bank_m0: list[np.ndarray],
    bank_m1: list[np.ndarray],
    preset_paths: list[str],
    families: list[str],
    mut_indices: np.ndarray,
    mut_audios: list[np.ndarray],
    dmc_indices: np.ndarray,
    dmc_audios: list[np.ndarray],
    sr: int,
    target_wav: np.ndarray | None = None,
    compare_dir: Path | None = None,
) -> EncoderScorecard:
    t0 = time.perf_counter()
    e_m0 = _l2_rows(encoder.encode(bank_m0, sample_rate=sr))
    t_enc = time.perf_counter() - t0
    ms_per_clip = 1000.0 * t_enc / max(len(bank_m0), 1)

    e_m1 = _l2_rows(encoder.encode(bank_m1, sample_rate=sr))
    e_mut = _l2_rows(encoder.encode(mut_audios, sample_rate=sr)) if mut_audios else np.empty((0, e_m0.shape[1]), dtype=np.float32)
    e_dmc = _l2_rows(encoder.encode(dmc_audios, sample_rate=sr)) if dmc_audios else np.empty((0, e_m0.shape[1]), dtype=np.float32)

    n = len(bank_m0)

    # 1. Leave-one-out timbre-family clustering + distractor false-positive rate (on bass presets)
    sim_self = e_m0 @ e_m0.T
    np.fill_diagonal(sim_self, -2.0)
    fam_t1 = 0
    fam_t3 = 0
    dist_fp = 0
    n_bass = 0
    for i in range(n):
        if families[i] == "distractor_nonbass":
            continue
        n_bass += 1
        top3 = np.argsort(-sim_self[i])[:3]
        if families[int(top3[0])] == families[i]:
            fam_t1 += 1
        if any(families[int(j)] == families[i] for j in top3):
            fam_t3 += 1
        if any(families[int(j)] == "distractor_nonbass" for j in top3):
            dist_fp += 1

    # 2. Mutated-knob exact preset recall (query -> G#1 bank)
    mut_t1 = 0
    mut_t5 = 0
    if len(mut_indices) > 0:
        sim_mut = e_mut @ e_m0.T
        for qi, gt_idx in enumerate(mut_indices):
            top5 = np.argsort(-sim_mut[qi])[:5]
            if int(top5[0]) == int(gt_idx):
                mut_t1 += 1
            if int(gt_idx) in [int(x) for x in top5]:
                mut_t5 += 1

    # 3. Simulated Demucs degradation exact preset recall (query -> G#1 bank)
    dmc_t1 = 0
    dmc_t5 = 0
    if len(dmc_indices) > 0:
        sim_dmc = e_dmc @ e_m0.T
        for qi, gt_idx in enumerate(dmc_indices):
            top5 = np.argsort(-sim_dmc[qi])[:5]
            if int(top5[0]) == int(gt_idx):
                dmc_t1 += 1
            if int(gt_idx) in [int(x) for x in top5]:
                dmc_t5 += 1

    # 4. Cross-pitch exact recall (G#1 query -> C2 bank)
    sim_xp = e_m0 @ e_m1.T
    xp_t1 = sum(int(np.argmax(sim_xp[i])) == i for i in range(n))

    # 5. Query real user target clip (against combined G#1 + C2 bank, deduped per preset)
    target_top5: list[dict[str, Any]] = []
    if target_wav is not None:
        q = _l2_rows(encoder.encode([target_wav], sample_rate=sr))[0]
        s0 = e_m0 @ q
        s1 = e_m1 @ q
        best_s = np.maximum(s0, s1)
        order = np.argsort(-best_s)[:5]
        for rank_i, idx_b in enumerate(order, start=1):
            ib = int(idx_b)
            target_top5.append(
                {
                    "rank": rank_i,
                    "preset": Path(preset_paths[ib]).name,
                    "family": families[ib],
                    "score": round(float(best_s[ib]), 4),
                    "preset_path": preset_paths[ib],
                }
            )
        if compare_dir is not None and order.size > 0:
            compare_dir.mkdir(parents=True, exist_ok=True)
            top_i = int(order[0])
            safe_stem = Path(preset_paths[top_i]).stem.replace(" ", "_")[:40]
            out_wav = compare_dir / f"{name}_top1_{safe_stem}.wav"
            sf.write(str(out_wav), bank_m0[top_i], sr, subtype="PCM_16")

    return EncoderScorecard(
        name=name,
        dim=int(e_m0.shape[1]),
        ms_per_clip=ms_per_clip,
        family_top1=100.0 * fam_t1 / max(n_bass, 1),
        family_top3=100.0 * fam_t3 / max(n_bass, 1),
        mutated_top1=100.0 * mut_t1 / max(len(mut_indices), 1),
        mutated_top5=100.0 * mut_t5 / max(len(mut_indices), 1),
        demucs_top1=100.0 * dmc_t1 / max(len(dmc_indices), 1),
        demucs_top5=100.0 * dmc_t5 / max(len(dmc_indices), 1),
        xpitch_top1=100.0 * xp_t1 / max(n, 1),
        distractor_fp_rate=100.0 * dist_fp / max(n_bass, 1),
        target_top5=target_top5,
    )


def run_benchmark(
    cache_path: Path,
    encoders_list: list[str],
    target_wav_path: Path | None = None,
    compare_dir: Path | None = None,
) -> list[EncoderScorecard]:
    with np.load(str(cache_path), allow_pickle=False) as data:
        meta = json.loads(str(data["meta_json"].item()))
        sr = int(meta["sample_rate"])
        preset_paths: list[str] = list(meta["preset_paths"])
        families: list[str] = list(meta["families"])
        bank_m0 = [row.astype(np.float32) / 32767.0 for row in data["bank_m0_pcm"]]
        bank_m1 = [row.astype(np.float32) / 32767.0 for row in data["bank_m1_pcm"]]
        mut_indices = np.asarray(data["mut_indices"], dtype=np.int32)
        mut_audios = [row.astype(np.float32) / 32767.0 for row in data["mut_pcm"]]
        dmc_indices = np.asarray(data["dmc_indices"], dtype=np.int32)
        dmc_audios = [row.astype(np.float32) / 32767.0 for row in data["dmc_pcm"]]

    target_wav: np.ndarray | None = None
    if target_wav_path is not None and target_wav_path.exists():
        raw_t, t_sr = sf.read(str(target_wav_path), dtype="float32")
        target_wav = to_mono_float32(raw_t)
        if int(t_sr) != sr:
            target_wav = resample_audio(target_wav, int(t_sr), sr)
        if compare_dir is not None:
            compare_dir.mkdir(parents=True, exist_ok=True)
            sf.write(str(compare_dir / "00_target_input_oneshot.wav"), target_wav, sr, subtype="PCM_16")

    shared_encodec: list[Any] = []
    shared_ast: list[tuple[Any, Any]] = []

    def _build_encodec(hp: bool) -> EnCodecEmbedder:
        if shared_encodec:
            return EnCodecEmbedder(highpass_growl=hp, shared_model=shared_encodec[0])
        obj = EnCodecEmbedder(highpass_growl=hp)
        shared_encodec.append(obj.model)
        return obj

    def _build_ast(hp: bool) -> ASTEmbedder:
        if shared_ast:
            return ASTEmbedder(highpass_growl=hp, shared_bundle=shared_ast[0])
        obj = ASTEmbedder(highpass_growl=hp)
        shared_ast.append((obj.fe, obj.model))
        return obj

    builders: dict[str, Any] = {
        "acoustic_v2": lambda: AcousticAudioEmbedder(sample_rate=sr),
        "growl_mfcc": lambda: GrowlMFCCEmbedder(sample_rate=sr),
        "encodec_24k": lambda: _build_encodec(False),
        "encodec_growl_hp": lambda: _build_encodec(True),
        "ast_audioset": lambda: _build_ast(False),
        "ast_growl_hp": lambda: _build_ast(True),
        "wavlm_growl_hp": lambda: WavLMEmbedder(highpass_growl=True),
    }

    scorecards: list[EncoderScorecard] = []
    for enc_name in encoders_list:
        if enc_name not in builders:
            print(f"[SKIP] Unknown encoder '{enc_name}'")
            continue
        print(f"\nRunning encoder '{enc_name}'...")
        try:
            enc_obj = builders[enc_name]()
            card = evaluate_encoder(
                name=enc_name,
                encoder=enc_obj,
                bank_m0=bank_m0,
                bank_m1=bank_m1,
                preset_paths=preset_paths,
                families=families,
                mut_indices=mut_indices,
                mut_audios=mut_audios,
                dmc_indices=dmc_indices,
                dmc_audios=dmc_audios,
                sr=sr,
                target_wav=target_wav,
                compare_dir=compare_dir,
            )
            scorecards.append(card)
        except Exception as exc:
            print(f"  [ERROR] Encoder '{enc_name}' failed: {type(exc).__name__}: {exc}")

    # Summary Table
    print("\n" + "=" * 106)
    print(
        f"{'Encoder':18s} | {'Dim':>4s} | {'ms/clip':>7s} | "
        f"{'Fam@1':>6s} {'Fam@3':>6s} | {'Mut@1':>6s} {'Mut@5':>6s} | "
        f"{'Dmc@1':>6s} {'Dmc@5':>6s} | {'XP@1':>6s} | {'DistFP':>6s}"
    )
    print("-" * 106)
    for c in scorecards:
        print(
            f"{c.name:18s} | {c.dim:4d} | {c.ms_per_clip:7.1f} | "
            f"{c.family_top1:5.1f}% {c.family_top3:5.1f}% | "
            f"{c.mutated_top1:5.1f}% {c.mutated_top5:5.1f}% | "
            f"{c.demucs_top1:5.1f}% {c.demucs_top5:5.1f}% | "
            f"{c.xpitch_top1:5.1f}% | {c.distractor_fp_rate:5.1f}%"
        )
    print("=" * 106)

    if target_wav is not None:
        print(f"\nTop-5 Real Presets Retrieved for '{target_wav_path}':")
        for c in scorecards:
            print(f"\n  [{c.name}]")
            for item in c.target_top5:
                print(
                    f"    #{item['rank']} ({item['score']:.4f}) [{item['family']:18s}] {item['preset']}"
                )

    if compare_dir is not None:
        compare_dir.mkdir(parents=True, exist_ok=True)
        out_json = compare_dir / "results.json"
        payload = [
            {
                "name": c.name,
                "dim": c.dim,
                "ms_per_clip": round(c.ms_per_clip, 2),
                "family_top1": round(c.family_top1, 2),
                "family_top3": round(c.family_top3, 2),
                "mutated_top1": round(c.mutated_top1, 2),
                "mutated_top5": round(c.mutated_top5, 2),
                "demucs_top1": round(c.demucs_top1, 2),
                "demucs_top5": round(c.demucs_top5, 2),
                "xpitch_top1": round(c.xpitch_top1, 2),
                "distractor_fp_rate": round(c.distractor_fp_rate, 2),
                "target_top5": c.target_top5,
            }
            for c in scorecards
        ]
        out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nSaved full benchmark results & A/B WAVs to: {compare_dir}")

    return scorecards


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Controlled ground-truth retrieval & perceptual representation benchmark."
    )
    parser.add_argument(
        "--catalog",
        type=Path,
        default=Path("data/expanded_presets/catalog.json"),
        help="Path to expanded preset catalog JSON.",
    )
    parser.add_argument(
        "--cache",
        type=Path,
        default=Path("data/benchmark_cache/bank.npz"),
        help="Path to cached rendered benchmark bank `.npz` (created once via Serum 2).",
    )
    parser.add_argument(
        "--rebuild-cache",
        action="store_true",
        help="Force re-rendering the benchmark bank through Serum 2 even if cache exists.",
    )
    parser.add_argument(
        "--encoders",
        type=str,
        default="acoustic_v2,growl_mfcc,encodec_24k,encodec_growl_hp,ast_audioset,ast_growl_hp,wavlm_growl_hp",
        help="Comma-separated list of perceptual encoders to benchmark.",
    )
    parser.add_argument(
        "--target-wav",
        type=Path,
        default=Path("outputs/full_mix_v4_multipitch_input_oneshot.wav"),
        help="Optional real input one-shot WAV to query across all encoders.",
    )
    parser.add_argument(
        "--compare-dir",
        type=Path,
        default=Path("outputs/benchmark_compare"),
        help="Directory to write results.json and Top-1 A/B WAVs.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Synth config JSON path.",
    )
    parser.add_argument(
        "--vst-path",
        type=Path,
        default=None,
        help="Optional override path to Serum2.vst3.",
    )
    parser.add_argument(
        "--backend",
        choices=["pedalboard", "dawdreamer"],
        default="pedalboard",
        help="VST3 host backend.",
    )
    args = parser.parse_args(argv)

    if args.rebuild_cache or not args.cache.exists():
        render_and_cache_bank(
            catalog_path=args.catalog,
            cache_path=args.cache,
            config_path=args.config,
            vst_path=args.vst_path,
            backend=args.backend,
        )
    else:
        print(f"Using cached benchmark bank: {args.cache} (pass --rebuild-cache to re-render)")

    enc_list = [e.strip() for e in args.encoders.split(",") if e.strip()]
    run_benchmark(
        cache_path=args.cache,
        encoders_list=enc_list,
        target_wav_path=args.target_wav if args.target_wav.exists() else None,
        compare_dir=args.compare_dir,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
