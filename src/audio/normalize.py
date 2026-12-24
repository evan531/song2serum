"""Stage 2: Normalization enforcing the strict Dry One-Shot contract.

Contract between Stage 2 and Stage 3:
- Sample rate: 44,100 Hz
- Duration: 2.0 seconds (88,200 samples)
- Channels: Mono (1D `np.float32` array)
- Amplitude: Peak-normalized (max abs <= 1.0, target peak ~0.99 if non-silent)
- Pitch (V1 Bass): Cleanest sustained note sliced and pitch-normalized to C2 (MIDI 36)
"""

from __future__ import annotations

import math
import tempfile
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any, Literal

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt

from src.config import AudioContract

PitchBackend = Literal["auto", "basic-pitch", "crepe", "pyin", "autocorr"]
PitchShiftMode = Literal["resample", "none", "phase_vocoder"]


def midi_to_hz(midi_note: float) -> float:
    return 440.0 * (2.0 ** ((midi_note - 69.0) / 12.0))


def hz_to_midi(freq_hz: float) -> float:
    if freq_hz <= 0.0:
        raise ValueError("Frequency must be positive.")
    return 69.0 + 12.0 * math.log2(freq_hz / 440.0)


@dataclass
class DryOneShot:
    """Strict Stage 2 -> Stage 3 audio payload."""

    audio: np.ndarray  # 1D float32, shape (88200,)
    sample_rate: int
    metadata: dict[str, Any] = field(default_factory=dict)


def validate_dry_one_shot(
    audio: np.ndarray,
    contract: AudioContract | None = None,
    sample_rate: int | None = None,
) -> np.ndarray:
    """Validate and assert that `audio` satisfies the Dry One-Shot contract."""
    spec = contract or AudioContract()
    if sample_rate is not None and sample_rate != spec.sample_rate:
        raise ValueError(
            f"Sample rate mismatch: expected {spec.sample_rate} Hz, got {sample_rate} Hz."
        )
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim != 1:
        raise ValueError(f"Dry one-shot must be 1D mono, got shape {arr.shape}.")
    if arr.shape[0] != spec.num_samples:
        raise ValueError(
            f"Dry one-shot length mismatch: expected {spec.num_samples} samples "
            f"({spec.duration_sec}s @ {spec.sample_rate}Hz), got {arr.shape[0]}."
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError("Dry one-shot contains NaN or Inf values.")
    peak = float(np.max(np.abs(arr))) if arr.size else 0.0
    if peak > 1.0 + 1e-4:
        raise ValueError(f"Dry one-shot is not peak-normalized: max abs = {peak:.4f}.")
    return arr


def to_mono_float32(audio: np.ndarray) -> np.ndarray:
    """Convert mono or multichannel audio to 1D float32."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        return arr
    if arr.ndim == 2:
        # Handle either (channels, samples) or (samples, channels)
        if arr.shape[0] <= 8 and arr.shape[0] < arr.shape[1]:
            return np.mean(arr, axis=0, dtype=np.float32)
        return np.mean(arr, axis=1, dtype=np.float32)
    raise ValueError(f"Unsupported audio shape: {arr.shape}")


def resample_audio(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr:
        return np.asarray(audio, dtype=np.float32)
    g = math.gcd(int(orig_sr), int(target_sr))
    up = int(target_sr) // g
    down = int(orig_sr) // g
    return resample_poly(audio, up, down).astype(np.float32)


def peak_normalize(audio: np.ndarray, target_peak: float = 0.99, eps: float = 1e-7) -> tuple[np.ndarray, float]:
    """Peak-normalize mono audio to `target_peak`. Returns (normalized, original_peak)."""
    arr = np.asarray(audio, dtype=np.float32)
    peak = float(np.max(np.abs(arr))) if arr.size else 0.0
    if peak < eps:
        return np.zeros_like(arr, dtype=np.float32), peak
    return (arr * (target_peak / peak)).astype(np.float32), peak


def pad_or_trim(audio: np.ndarray, num_samples: int) -> np.ndarray:
    arr = np.asarray(audio, dtype=np.float32)
    if arr.shape[0] == num_samples:
        return arr
    if arr.shape[0] > num_samples:
        return arr[:num_samples].copy()
    out = np.zeros(num_samples, dtype=np.float32)
    out[: arr.shape[0]] = arr
    return out


def apply_edge_fades(
    audio: np.ndarray,
    sample_rate: int,
    fade_in_ms: float = 3.0,
    fade_out_ms: float = 15.0,
) -> np.ndarray:
    out = audio.copy()
    n = out.shape[0]
    fade_in = min(int(sample_rate * fade_in_ms / 1000.0), n // 4)
    fade_out = min(int(sample_rate * fade_out_ms / 1000.0), n // 4)
    if fade_in > 1:
        out[:fade_in] *= np.linspace(0.0, 1.0, fade_in, dtype=np.float32)
    if fade_out > 1:
        out[-fade_out:] *= np.linspace(1.0, 0.0, fade_out, dtype=np.float32)
    return out


def pitch_shift_audio(
    audio: np.ndarray,
    sample_rate: int,
    semitones: float,
    mode: PitchShiftMode = "resample",
) -> np.ndarray:
    """Shift pitch by `semitones` using clean polyphase resampling (default) or phase vocoder.

    Why `resample` is the default for bass one-shots:
    Phase-vocoder pitch shifting (`librosa.effects.pitch_shift`) smears transients and
    destroys harmonic phase coherence on distorted/sub bass. Band-limited polyphase
    resampling (`scipy.signal.resample_poly`) preserves full punch, sub weight, and
    distortion harmonics cleanly, matching sampler Classic-mode transposition.
    """
    arr = np.asarray(audio, dtype=np.float32)
    if mode == "none" or abs(semitones) < 1e-3:
        return arr.astype(np.float32, copy=True)

    if mode == "phase_vocoder":
        try:
            import librosa

            shifted = librosa.effects.pitch_shift(
                y=arr,
                sr=sample_rate,
                n_steps=float(semitones),
            )
            return pad_or_trim(shifted.astype(np.float32), len(arr))
        except ImportError:
            pass

    # Clean band-limited polyphase resampling (ratio > 1 pitches UP -> shorter audio)
    ratio = 2.0 ** (float(semitones) / 12.0)
    frac = Fraction(1.0 / ratio).limit_denominator(512)
    shifted = resample_poly(arr, frac.numerator, frac.denominator).astype(np.float32)
    return pad_or_trim(shifted, len(arr))


@dataclass
class _DetectedNote:
    start_sec: float
    end_sec: float
    midi_pitch: float
    confidence: float
    backend: str


class BassOneShotNormalizer:
    """Stage 2 preprocessor for V1 monophonic bass stems.

    Runs monophonic pitch detection (`basic-pitch` or `crepe`, with `librosa.pyin`
    and pure-NumPy/SciPy autocorrelation fallbacks), slices the cleanest sustained
    note, pitch-normalizes it to C2 (MIDI 36), and enforces the 2.0s / 44.1kHz /
    mono / peak-normalized contract.
    """

    def __init__(
        self,
        contract: AudioContract | None = None,
        pitch_backend: PitchBackend = "auto",
        pitch_shift_mode: PitchShiftMode = "resample",
        min_pitch_confidence: float = 0.55,
        min_bass_hz: float = 27.5,  # A0
        max_bass_hz: float = 261.63,  # C4
        min_note_sec: float = 0.2,
    ) -> None:
        self.contract = contract or AudioContract()
        self.pitch_backend = pitch_backend
        self.pitch_shift_mode: PitchShiftMode = pitch_shift_mode
        self.min_pitch_confidence = float(min_pitch_confidence)
        self.min_bass_hz = min_bass_hz
        self.max_bass_hz = max_bass_hz
        self.min_note_sec = min_note_sec

    def normalize(
        self,
        audio: np.ndarray,
        sample_rate: int,
        extra_metadata: dict[str, Any] | None = None,
        start_sec: float | None = None,
        slice_duration_sec: float | None = None,
    ) -> DryOneShot:
        """Convert an arbitrary isolated bass stem into a strict DryOneShot.

        Args:
            audio: Input waveform (mono or multichannel).
            sample_rate: Input sample rate in Hz.
            extra_metadata: Optional extra metadata merged into `DryOneShot.metadata`.
            start_sec: Optional manual slice start time in seconds (overrides auto-slicing).
            slice_duration_sec: Optional slice duration in seconds (default: `contract.duration_sec`).
        """
        mono = to_mono_float32(audio)
        sr = self.contract.sample_rate
        mono = resample_audio(mono, sample_rate, sr)

        if mono.size == 0 or float(np.max(np.abs(mono))) < 1e-6:
            zeros = np.zeros(self.contract.num_samples, dtype=np.float32)
            return DryOneShot(
                audio=zeros,
                sample_rate=sr,
                metadata={
                    **(extra_metadata or {}),
                    "silent": True,
                    "detected_midi": None,
                    "detected_hz": None,
                    "pitch_shift_semitones": 0.0,
                    "pitch_shift_mode": self.pitch_shift_mode,
                    "target_midi": self.contract.target_midi_note,
                    "pitch_backend": "none",
                },
            )

        if start_sec is not None:
            dur = float(
                self.contract.duration_sec
                if slice_duration_sec is None
                else min(slice_duration_sec, self.contract.duration_sec)
            )
            start_idx = max(0, min(int(round(start_sec * sr)), max(len(mono) - 1, 0)))
            end_idx = min(len(mono), start_idx + max(1, int(round(dur * sr))))
            sliced_raw = mono[start_idx:end_idx]
            if self.pitch_shift_mode == "none":
                # Still run fast autocorr (~20ms) so Stage 4 can play the exact detected MIDI note
                est = self._detect_with_autocorr(sliced_raw, sr)
                note = _DetectedNote(
                    start_sec=start_idx / float(sr),
                    end_sec=end_idx / float(sr),
                    midi_pitch=est.midi_pitch,
                    confidence=est.confidence,
                    backend="manual+autocorr",
                )
            else:
                note = self._detect_best_note(sliced_raw, sr)
        elif self.pitch_shift_mode == "none":
            # When pitch shifting is disabled (e.g. FM/riddim/dubstep growls with pitch movement),
            # slice one clean loud bass hit via low-bass onset detection, and estimate its pitch
            # via fast autocorr so Stage 4 refinement/preview can match the exact note.
            start_idx, end_idx = self._find_best_onset_window(mono, sr)
            sliced_raw = mono[start_idx:end_idx]
            est = self._detect_with_autocorr(sliced_raw, sr)
            note = _DetectedNote(
                start_sec=start_idx / float(sr),
                end_sec=end_idx / float(sr),
                midi_pitch=est.midi_pitch,
                confidence=est.confidence,
                backend="onset_energy+autocorr",
            )
        else:
            note = self._detect_best_note(mono, sr)
            start_idx = max(0, int(round(note.start_sec * sr)))
            end_idx = min(len(mono), int(round(note.end_sec * sr)))
            if end_idx - start_idx < int(0.05 * sr):
                start_idx, end_idx = self._find_best_onset_window(mono, sr)
            sliced_raw = mono[start_idx:end_idx]

        sliced = apply_edge_fades(sliced_raw, sr)
        sliced = pad_or_trim(sliced, self.contract.num_samples)

        # Only pitch-shift when enabled AND confidence meets threshold (avoid shifting on noisy guesses)
        shift_skipped_reason: str | None = None
        if self.pitch_shift_mode == "none":
            clamped_shift = 0.0
            shift_skipped_reason = "disabled"
        elif note.confidence < self.min_pitch_confidence:
            clamped_shift = 0.0
            shift_skipped_reason = (
                f"low_confidence({note.confidence:.2f}<{self.min_pitch_confidence:.2f})"
            )
        else:
            raw_shift = float(self.contract.target_midi_note) - float(note.midi_pitch)
            clamped_shift = float(np.clip(raw_shift, -12.0, 12.0))

        shifted = pitch_shift_audio(
            sliced, sr, clamped_shift, mode=self.pitch_shift_mode
        )
        shifted = pad_or_trim(shifted, self.contract.num_samples)

        normalized, orig_peak = peak_normalize(shifted, target_peak=0.99)
        validated = validate_dry_one_shot(normalized, self.contract, sr)

        metadata: dict[str, Any] = {
            **(extra_metadata or {}),
            "silent": False,
            "detected_midi": round(float(note.midi_pitch), 3),
            "detected_hz": round(midi_to_hz(float(note.midi_pitch)), 3),
            "target_midi": self.contract.target_midi_note,
            "target_note_name": self.contract.target_note_name,
            "pitch_shift_semitones": round(clamped_shift, 3),
            "pitch_shift_mode": self.pitch_shift_mode,
            "pitch_shift_skipped": shift_skipped_reason,
            "manual_slice": start_sec is not None,
            "slice_start_sec": round(start_idx / sr, 4),
            "slice_end_sec": round(end_idx / sr, 4),
            "pitch_confidence": round(float(note.confidence), 4),
            "pitch_backend": note.backend,
            "original_peak": round(orig_peak, 6),
        }
        return DryOneShot(audio=validated, sample_rate=sr, metadata=metadata)

    def _find_best_onset_window(self, mono: np.ndarray, sr: int) -> tuple[int, int]:
        """Isolate ONE clean bass hit (onset -> energy valley / next onset, up to 2.0s).

        On fast rhythmic drops (riddim/dubstep/house), this extracts a single bass hit
        (~0.3s-0.8s) instead of grabbing 4-5 consecutive hits. On sustained basses
        (Reese/808/sub), it keeps the full sustained note up to 2.0s.
        """
        n = len(mono)
        max_win = min(n, self.contract.num_samples)
        if n <= int(0.4 * sr):
            return 0, n

        # Low-pass filter (<250 Hz) to measure true low-bass energy alongside full-band RMS
        if n >= 32 and 250.0 < 0.5 * sr:
            sos = butter(4, 250.0 / (0.5 * sr), btype="low", output="sos")
            bass_mono = sosfiltfilt(sos, np.asarray(mono, dtype=np.float64)).astype(np.float32)
            if not np.all(np.isfinite(bass_mono)):
                bass_mono = mono
        else:
            bass_mono = mono

        # Short-time full-band and low-bass RMS envelopes (10ms hop, 25ms frame)
        hop = max(1, int(0.010 * sr))
        frame = max(hop, int(0.025 * sr))
        num_frames = max(1, 1 + (n - frame) // hop)
        rms = np.empty(num_frames, dtype=np.float32)
        bass_rms = np.empty(num_frames, dtype=np.float32)
        for i in range(num_frames):
            start_f = i * hop
            end_f = start_f + frame
            seg = mono[start_f:end_f]
            rms[i] = float(np.sqrt(np.mean(seg * seg) + 1e-12))
            bseg = bass_mono[start_f:end_f]
            bass_rms[i] = float(np.sqrt(np.mean(bseg * bseg) + 1e-12))

        max_rms = float(np.max(rms))
        if max_rms < 1e-6:
            return 0, max_win
        max_bass_rms = float(np.max(bass_rms))
        has_low_bass = max_bass_rms > 0.05 * max_rms

        # Positive energy flux highlights note attacks/onsets
        flux = np.maximum(0.0, np.diff(rms, prepend=0.0))
        max_flux = float(np.max(flux))
        min_hit_frames = max(1, int(0.22 / 0.010))   # >= 220ms
        max_hit_frames = max(min_hit_frames, max_win // hop)

        # Collect strong onset peaks (local maxima in flux with loud audio right after)
        onsets: list[int] = []
        if max_flux > 1e-6:
            flux_thresh = 0.20 * max_flux
            for i in range(num_frames):
                if flux[i] < flux_thresh:
                    continue
                lo = max(0, i - 3)
                hi = min(num_frames, i + 4)
                if flux[i] < float(np.max(flux[lo:hi])):
                    continue
                after_hi = min(num_frames, i + 12)
                if float(np.max(rms[i:after_hi])) < 0.40 * max_rms:
                    continue
                if has_low_bass and float(np.max(bass_rms[i:after_hi])) < 0.30 * max_bass_rms:
                    continue
                if not onsets or (i - onsets[-1]) >= 12:  # >= 120ms apart
                    onsets.append(i)

        if not onsets and has_low_bass:
            bass_flux = np.maximum(0.0, np.diff(bass_rms, prepend=0.0))
            max_bass_flux = float(np.max(bass_flux))
            if max_bass_flux > 1e-6:
                bflux_thresh = 0.20 * max_bass_flux
                for i in range(num_frames):
                    if bass_flux[i] < bflux_thresh:
                        continue
                    lo = max(0, i - 3)
                    hi = min(num_frames, i + 4)
                    if bass_flux[i] < float(np.max(bass_flux[lo:hi])):
                        continue
                    after_hi = min(num_frames, i + 12)
                    if float(np.max(bass_rms[i:after_hi])) < 0.30 * max_bass_rms:
                        continue
                    if not onsets or (i - onsets[-1]) >= 12:  # >= 120ms apart
                        onsets.append(i)

        if not onsets:
            # Fallback: start at the first frame reaching 40% of peak RMS (and 30% of peak bass RMS)
            if has_low_bass:
                above = np.flatnonzero(
                    (rms >= 0.40 * max_rms) & (bass_rms >= 0.30 * max_bass_rms)
                )
                if not above.size:
                    above = np.flatnonzero(bass_rms >= 0.30 * max_bass_rms)
            else:
                above = np.flatnonzero(rms >= 0.40 * max_rms)
            if not above.size:
                above = np.flatnonzero(rms >= 0.40 * max_rms)
            onsets = [int(above[0])] if above.size else [0]

        best_span: tuple[int, int] | None = None
        best_score = -1.0

        for idx_pos, o in enumerate(onsets):
            end_limit = min(num_frames, o + max_hit_frames)
            if end_limit - o < min_hit_frames:
                continue

            # Determine where this single hit ends (next onset OR clear energy valley)
            next_onset = onsets[idx_pos + 1] if (idx_pos + 1) < len(onsets) else end_limit
            hit_end = min(end_limit, next_onset)

            # Look for an earlier energy dip (<18% of this hit's peak) after at least 220ms
            peak_in_hit = float(np.max(rms[o : min(hit_end, o + 25)]))
            valley_thresh = 0.18 * peak_in_hit
            for f in range(o + min_hit_frames, hit_end):
                if rms[f] < valley_thresh:
                    hit_end = min(hit_end, f + 4)  # include tiny 40ms tail
                    break

            # If a clear next onset truncated right on top of the hit, back off 15ms
            if hit_end == next_onset and (hit_end - o) > min_hit_frames + 2:
                hit_end -= 2

            dur_frames = hit_end - o
            if dur_frames < min_hit_frames:
                continue

            hit_rms = float(np.sqrt(np.mean(rms[o:hit_end] ** 2) + 1e-12))
            hit_bass_rms = float(np.sqrt(np.mean(bass_rms[o:hit_end] ** 2) + 1e-12))
            dur_sec = dur_frames * 0.010
            # Prefer loud, clean hits with strong <250Hz bass weight (capped at 1.2s so rhythmic hits compete cleanly)
            if has_low_bass:
                score = (hit_bass_rms ** 2) * hit_rms * min(dur_sec, 1.2)
            else:
                score = (hit_rms ** 2) * min(dur_sec, 1.2)
            if score > best_score:
                best_score = score
                best_span = (o, hit_end)

        if best_span is None:
            o = onsets[0]
            start_idx = max(0, o * hop - int(0.005 * sr))
            return start_idx, min(n, start_idx + max_win)

        o_start, o_end = best_span
        start_idx = max(0, o_start * hop - int(0.005 * sr))
        end_idx = min(n, o_end * hop, start_idx + max_win)
        return start_idx, end_idx

    def _detect_best_note(self, mono: np.ndarray, sr: int) -> _DetectedNote:
        order: list[str]
        if self.pitch_backend == "auto":
            order = ["basic-pitch", "crepe", "pyin", "autocorr"]
        else:
            order = [self.pitch_backend]

        last_err: Exception | None = None
        fallback_note: _DetectedNote | None = None
        for backend in order:
            try:
                if backend == "basic-pitch":
                    note = self._detect_with_basic_pitch(mono, sr)
                elif backend == "crepe":
                    note = self._detect_with_crepe(mono, sr)
                elif backend == "pyin":
                    note = self._detect_with_pyin(mono, sr)
                elif backend == "autocorr":
                    note = self._detect_with_autocorr(mono, sr)
                else:
                    continue

                if note.confidence > 0.0 or self.pitch_backend != "auto":
                    return note
                fallback_note = note
            except ImportError as exc:
                last_err = exc
                if self.pitch_backend != "auto":
                    raise
                continue
            except Exception as exc:
                last_err = exc
                if self.pitch_backend != "auto":
                    raise
                continue

        if fallback_note is not None:
            return fallback_note
        raise RuntimeError(f"All pitch detection backends failed: {last_err}")

    def _detect_with_basic_pitch(self, mono: np.ndarray, sr: int) -> _DetectedNote:
        from basic_pitch.inference import predict
        import soundfile as sf

        # Windows-safe temp directory: write, close, then pass path to basic_pitch
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_wav = Path(tmpdir) / "stem.wav"
            sf.write(str(tmp_wav), mono, sr, subtype="PCM_16")
            _model_out, _midi_data, note_events = predict(str(tmp_wav))

        best: _DetectedNote | None = None
        best_score = -1.0
        for start_t, end_t, pitch_midi, amplitude, *_rest in note_events:
            dur = float(end_t - start_t)
            hz = midi_to_hz(float(pitch_midi))
            if dur < self.min_note_sec or not (self.min_bass_hz <= hz <= self.max_bass_hz):
                continue
            score = min(dur, self.contract.duration_sec) * float(amplitude)
            if score > best_score:
                best_score = score
                best = _DetectedNote(
                    start_sec=float(start_t),
                    end_sec=min(float(end_t), float(start_t) + self.contract.duration_sec),
                    midi_pitch=float(pitch_midi),
                    confidence=float(amplitude),
                    backend="basic-pitch",
                )

        if best is None:
            return self._detect_with_autocorr(mono, sr)
        return best

    def _detect_with_crepe(self, mono: np.ndarray, sr: int) -> _DetectedNote:
        import torch
        import torchcrepe

        hop_length = int(sr * 0.01)  # 10ms frames
        audio_t = torch.from_numpy(mono).unsqueeze(0)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        f0, periodicity = torchcrepe.predict(
            audio_t,
            sr,
            hop_length=hop_length,
            fmin=self.min_bass_hz,
            fmax=self.max_bass_hz,
            model="tiny",
            batch_size=512,
            device=device,
            return_periodicity=True,
        )
        f0_np = f0.squeeze(0).cpu().numpy()
        conf_np = periodicity.squeeze(0).cpu().numpy()
        return self._select_sustained_segment(
            mono, sr, f0_np, conf_np, hop_length, backend="crepe"
        )

    def _detect_with_pyin(self, mono: np.ndarray, sr: int) -> _DetectedNote:
        import librosa

        hop_length = 512
        f0, voiced_flag, voiced_probs = librosa.pyin(
            mono,
            fmin=self.min_bass_hz,
            fmax=self.max_bass_hz,
            sr=sr,
            frame_length=4096,
            hop_length=hop_length,
        )
        f0_clean = np.nan_to_num(f0, nan=0.0)
        conf = np.where(voiced_flag, np.nan_to_num(voiced_probs, nan=0.0), 0.0)
        return self._select_sustained_segment(
            mono, sr, f0_clean, conf, hop_length, backend="pyin"
        )

    def _detect_with_autocorr(self, mono: np.ndarray, sr: int) -> _DetectedNote:
        """Pure NumPy autocorrelation pitch tracker for monophonic bass."""
        frame_len = 4096
        hop_length = 1024
        if len(mono) < frame_len:
            mono_pad = pad_or_trim(mono, frame_len)
        else:
            mono_pad = mono

        num_frames = max(1, 1 + (len(mono_pad) - frame_len) // hop_length)
        min_lag = max(1, int(sr / self.max_bass_hz))
        max_lag = min(frame_len // 2, int(sr / self.min_bass_hz))

        f0 = np.zeros(num_frames, dtype=np.float32)
        conf = np.zeros(num_frames, dtype=np.float32)
        window = np.hanning(frame_len).astype(np.float32)

        for i in range(num_frames):
            start = i * hop_length
            frame = mono_pad[start : start + frame_len]
            if len(frame) < frame_len:
                frame = pad_or_trim(frame, frame_len)
            rms = float(np.sqrt(np.mean(frame * frame)))
            if rms < 1e-4:
                continue
            w = frame * window
            # FFT-based autocorrelation
            n_fft = 1 << (2 * frame_len - 1).bit_length()
            spec = np.fft.rfft(w, n=n_fft)
            ac = np.fft.irfft(spec * np.conj(spec), n=n_fft)[:frame_len]
            if ac[0] <= 1e-9:
                continue
            ac_norm = ac / ac[0]
            region = ac_norm[min_lag : max_lag + 1]
            if region.size == 0:
                continue
            peak_offset = int(np.argmax(region))
            peak_val = float(region[peak_offset])
            lag = min_lag + peak_offset

            # Parabolic interpolation around peak lag for sub-sample accuracy
            if 0 < lag < len(ac_norm) - 1:
                y0, y1, y2 = ac_norm[lag - 1], ac_norm[lag], ac_norm[lag + 1]
                denom = y0 - 2.0 * y1 + y2
                if abs(denom) > 1e-9:
                    delta = 0.5 * (y0 - y2) / denom
                    lag = float(lag) + float(np.clip(delta, -0.5, 0.5))

            if peak_val > 0.25 and lag > 0:
                f0[i] = float(sr) / float(lag)
                conf[i] = max(0.0, min(1.0, peak_val))

        return self._select_sustained_segment(
            mono, sr, f0, conf, hop_length, backend="autocorr"
        )

    def _select_sustained_segment(
        self,
        mono: np.ndarray,
        sr: int,
        f0: np.ndarray,
        conf: np.ndarray,
        hop_length: int,
        backend: str,
    ) -> _DetectedNote:
        """Select the cleanest sustained monophonic bass note segment."""
        frame_dur = hop_length / float(sr)
        valid = (f0 >= self.min_bass_hz) & (f0 <= self.max_bass_hz) & (conf >= 0.35)

        if not np.any(valid):
            # Fallback: pick the loudest 2.0s window in the clip (instead of blindly [0, 2s])
            win_samples = min(len(mono), self.contract.num_samples)
            step = max(1, int(0.1 * sr))
            best_start = 0
            best_rms = -1.0
            for s_idx in range(0, max(1, len(mono) - win_samples + 1), step):
                seg = mono[s_idx : s_idx + win_samples]
                rms = float(np.sqrt(np.mean(seg * seg) + 1e-12))
                if rms > best_rms:
                    best_rms = rms
                    best_start = s_idx
            start_sec = best_start / float(sr)
            end_sec = min(len(mono) / float(sr), start_sec + self.contract.duration_sec)
            return _DetectedNote(
                start_sec=start_sec,
                end_sec=end_sec,
                midi_pitch=float(self.contract.target_midi_note),
                confidence=0.0,
                backend=backend,
            )

        midi_track = np.zeros_like(f0, dtype=np.float32)
        midi_track[valid] = 69.0 + 12.0 * np.log2(f0[valid] / 440.0)

        # Group contiguous voiced frames whose pitch stays within +/- 0.75 semitones
        segments: list[tuple[int, int]] = []
        seg_start: int | None = None
        seg_ref_midi: float = 0.0

        for idx in range(len(f0)):
            if valid[idx]:
                if seg_start is None:
                    seg_start = idx
                    seg_ref_midi = float(midi_track[idx])
                elif abs(float(midi_track[idx]) - seg_ref_midi) > 0.75:
                    segments.append((seg_start, idx))
                    seg_start = idx
                    seg_ref_midi = float(midi_track[idx])
            else:
                if seg_start is not None:
                    segments.append((seg_start, idx))
                    seg_start = None
        if seg_start is not None:
            segments.append((seg_start, len(f0)))

        clip_peak = float(np.max(np.abs(mono))) if mono.size else 0.0
        clip_dur = len(mono) / float(sr)
        min_tail_room = min(0.5, clip_dur * 0.5)
        best_seg: tuple[int, int] | None = None
        best_score = -1.0
        for s, e in segments:
            dur = (e - s) * frame_dur
            seg_start_sec = s * frame_dur
            # Reject tiny tail blips at the very end of the file
            if clip_dur - seg_start_sec < min_tail_room:
                continue
            start_sample = s * hop_length
            end_sample = min(len(mono), e * hop_length)
            seg_audio = mono[start_sample:end_sample]
            if seg_audio.size == 0:
                continue
            seg_peak = float(np.max(np.abs(seg_audio)))
            # Reject quiet tail/bleed artifacts (<35% of clip peak) so we never slice background noise
            if clip_peak > 1e-6 and seg_peak < 0.35 * clip_peak:
                continue
            rms = float(np.sqrt(np.mean(seg_audio * seg_audio) + 1e-12))
            mean_conf = float(np.mean(conf[s:e]))
            pitch_std = float(np.std(midi_track[s:e]))
            # Favor loud (rms^2), sustained, high-confidence, pitch-stable notes
            score = min(dur, self.contract.duration_sec) * (rms * rms) * mean_conf / (1.0 + pitch_std)
            if score > best_score:
                best_score = score
                best_seg = (s, e)

        if best_seg is None:
            start_idx, end_idx = self._find_best_onset_window(mono, sr)
            return _DetectedNote(
                start_sec=start_idx / float(sr),
                end_sec=end_idx / float(sr),
                midi_pitch=float(self.contract.target_midi_note),
                confidence=0.0,
                backend=backend,
            )

        s, e = best_seg
        median_midi = float(np.median(midi_track[s:e]))
        mean_conf = float(np.mean(conf[s:e]))
        start_sec = max(0.0, s * frame_dur - 0.01)
        # Keep the full 2.0s window from note onset (do not chop pitch-modulated bass early!)
        end_sec = min(clip_dur, start_sec + self.contract.duration_sec)

        return _DetectedNote(
            start_sec=start_sec,
            end_sec=end_sec,
            midi_pitch=median_midi,
            confidence=mean_conf,
            backend=backend,
        )
