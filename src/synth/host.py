"""Stage 4: Serum 2 VST3 host, preset discovery, MIDI rendering, and domain randomization.

Supports `pedalboard` (default, recommended for Windows VST3 stability) and
`dawdreamer` as an optional backend.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Sequence

import numpy as np

from src.audio.normalize import (
    pad_or_trim,
    peak_normalize,
    to_mono_float32,
    validate_dry_one_shot,
)
from src.config import AudioContract, ParamSpec, SynthConfig

SynthBackend = Literal["pedalboard", "dawdreamer"]

PRESET_EXTENSIONS = {".serumpreset", ".fxp"}


def _normalize_param_key(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", name.lower())


def discover_presets(
    presets_dir: Path | str | Sequence[Path | str],
    keywords: Sequence[str] | None = None,
    exclude_keywords: Sequence[str] | None = None,
    extensions: Sequence[str] | None = None,
) -> list[Path]:
    """Recursively discover `.SerumPreset` and `.fxp` files under one or more directories.

    Args:
        presets_dir: Root presets directory or sequence of directories (scanned recursively).
        keywords: Optional case-insensitive substrings to match against the
            relative file path/name (e.g., `["bass", "sub", "reese", "808"]`).
            If empty or None, all discovered presets are returned.
        exclude_keywords: Optional case-insensitive substrings to exclude
            (e.g., `["sfx", "riser", "sweep", "drum", "vocal"]`).
        extensions: Optional lowercase extension whitelist (defaults to `PRESET_EXTENSIONS`).
    """
    if isinstance(presets_dir, (Path, str)):
        roots = [Path(presets_dir)]
    else:
        roots = [Path(d) for d in presets_dir if d is not None]

    allowed_exts = (
        {e.lower() if e.startswith(".") else f".{e.lower()}" for e in extensions}
        if extensions is not None
        else PRESET_EXTENSIONS
    )
    kw_lower = [k.lower().strip() for k in (keywords or []) if k and k.strip()]
    excl_lower = [k.lower().strip() for k in (exclude_keywords or []) if k and k.strip()]

    matched: list[Path] = []
    seen: set[str] = set()
    for root in roots:
        if not root.exists():
            continue
        for path in root.rglob("*"):
            if not path.is_file():
                continue
            if path.suffix.lower() not in allowed_exts:
                continue
            rel_str = str(path.relative_to(root)).lower()
            if excl_lower and any(ex in rel_str for ex in excl_lower):
                continue
            if kw_lower and not any(kw in rel_str for kw in kw_lower):
                continue
            try:
                key = str(path.resolve()).lower()
            except OSError:
                key = str(path).lower()
            if key in seen:
                continue
            seen.add(key)
            matched.append(path)

    matched.sort(key=lambda p: str(p).lower())
    return matched


def load_preset_manifest(manifest_path: Path | str) -> list[Path]:
    """Load an ordered list of existing preset paths from a JSON catalog/manifest file."""
    path = Path(manifest_path)
    if not path.exists():
        raise FileNotFoundError(f"Preset manifest not found: {path}")

    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        entries = raw
    elif isinstance(raw, dict):
        entries = raw.get("all_presets") or raw.get("presets") or []
    else:
        raise ValueError(f"Unsupported preset manifest format in: {path}")

    resolved: list[Path] = []
    seen: set[str] = set()
    for item in entries:
        p = Path(str(item))
        if not p.is_absolute():
            rel_candidate = path.parent / p
            p = rel_candidate if rel_candidate.exists() else p
        if not p.exists() or not p.is_file():
            continue
        try:
            key = str(p.resolve()).lower()
        except OSError:
            key = str(p).lower()
        if key not in seen:
            seen.add(key)
            resolved.append(p)
    return resolved


def evaluate_bass_audio_quality(
    audio: np.ndarray,
    sample_rate: int = 44100,
    min_rms: float = 1e-3,
    min_low_energy_ratio: float = 0.08,
    min_active_sec: float = 0.15,
    low_band_hz: tuple[float, float] = (25.0, 400.0),
) -> tuple[bool, dict[str, float]]:
    """Assess whether a rendered C2 one-shot is an audible, non-degenerate bass sound.

    Checks finiteness, RMS loudness, low-bass/low-mid spectral energy ratio (25-400 Hz),
    and active audible duration (>= -28 dB relative to peak frame).
    """
    mono = to_mono_float32(audio)
    if mono.size == 0 or not np.all(np.isfinite(mono)):
        return False, {"rms": 0.0, "low_energy_ratio": 0.0, "active_sec": 0.0}

    rms = float(np.sqrt(np.mean(np.square(mono, dtype=np.float64))))
    if rms < min_rms:
        return False, {"rms": rms, "low_energy_ratio": 0.0, "active_sec": 0.0}

    # Active audible duration via 25ms / 10ms RMS frames
    frame_len = max(1, min(int(0.025 * sample_rate), mono.size))
    hop = max(1, min(int(0.010 * sample_rate), frame_len))
    n_frames = 1 + max(0, (mono.size - frame_len) // hop)
    frame_rms = np.empty(n_frames, dtype=np.float64)
    for i in range(n_frames):
        s = i * hop
        seg = mono[s : s + frame_len]
        frame_rms[i] = np.sqrt(float(np.mean(seg.astype(np.float64) ** 2)) + 1e-12)

    peak_frame = float(np.max(frame_rms))
    thresh = peak_frame * (10.0 ** (-28.0 / 20.0))
    active_frames = int(np.sum(frame_rms >= thresh))
    active_sec = (active_frames * hop) / float(sample_rate)

    # Full-clip power spectrum ratio in [low_lo, low_hi] vs [25 Hz, Nyquist]
    centered = mono.astype(np.float64) - float(np.mean(mono, dtype=np.float64))
    spec_power = np.abs(np.fft.rfft(centered)) ** 2
    freqs = np.fft.rfftfreq(centered.size, d=1.0 / float(sample_rate))
    audible_mask = freqs >= low_band_hz[0]
    low_mask = (freqs >= low_band_hz[0]) & (freqs <= low_band_hz[1])
    total_power = float(np.sum(spec_power[audible_mask])) + 1e-12
    low_power = float(np.sum(spec_power[low_mask]))
    low_ratio = low_power / total_power

    metrics = {
        "rms": round(rms, 6),
        "low_energy_ratio": round(low_ratio, 4),
        "active_sec": round(active_sec, 4),
    }
    ok = (
        rms >= min_rms
        and low_ratio >= min_low_energy_ratio
        and active_sec >= min_active_sec
    )
    return ok, metrics


@dataclass
class VSTParamInfo:
    """Metadata for an exposed VST3 automation parameter."""

    index: int
    name: str
    raw_value: float
    min_value: float = 0.0
    max_value: float = 1.0


def apply_domain_randomization(
    audio: np.ndarray,
    sample_rate: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply subtle mix/separation-like domain randomization (reverb, compression, EQ tilt).

    Uses `pedalboard` effects when installed, with a lightweight SciPy fallback.
    """
    arr = np.asarray(audio, dtype=np.float32)
    meta: dict[str, Any] = {"applied": True}

    try:
        import pedalboard as pb

        effects: list[Any] = []

        # Light EQ tilt (low/high shelf)
        low_gain_db = float(rng.uniform(-3.0, 3.0))
        high_gain_db = float(rng.uniform(-4.0, 3.0))
        effects.append(pb.LowShelfFilter(cutoff_frequency_hz=120.0, gain_db=low_gain_db))
        effects.append(pb.HighShelfFilter(cutoff_frequency_hz=2500.0, gain_db=high_gain_db))
        meta["low_shelf_db"] = round(low_gain_db, 2)
        meta["high_shelf_db"] = round(high_gain_db, 2)

        # Light compression (50% chance)
        if rng.random() < 0.5:
            threshold_db = float(rng.uniform(-18.0, -6.0))
            ratio = float(rng.uniform(1.5, 4.0))
            effects.append(
                pb.Compressor(
                    threshold_db=threshold_db,
                    ratio=ratio,
                    attack_ms=10.0,
                    release_ms=100.0,
                )
            )
            meta["compressor_threshold_db"] = round(threshold_db, 2)
            meta["compressor_ratio"] = round(ratio, 2)

        # Light reverb (40% chance)
        if rng.random() < 0.4:
            room_size = float(rng.uniform(0.05, 0.35))
            wet_level = float(rng.uniform(0.03, 0.18))
            effects.append(
                pb.Reverb(
                    room_size=room_size,
                    damping=0.6,
                    wet_level=wet_level,
                    dry_level=1.0 - wet_level * 0.5,
                )
            )
            meta["reverb_room"] = round(room_size, 3)
            meta["reverb_wet"] = round(wet_level, 3)

        board = pb.Pedalboard(effects)
        # pedalboard expects (channels, samples) or (samples,)
        processed = board(arr, sample_rate)
        processed = to_mono_float32(processed)
        processed = pad_or_trim(processed, len(arr))
        processed, _ = peak_normalize(processed, target_peak=0.99)
        meta["backend"] = "pedalboard"
        return processed, meta
    except ImportError:
        pass

    # Pure-SciPy fallback: subtle low-pass / high-shelf tilt + soft saturation
    from scipy.signal import butter, sosfilt

    cutoff = float(rng.uniform(1800.0, 12000.0))
    sos = butter(2, cutoff / (0.5 * sample_rate), btype="low", output="sos")
    filtered = sosfilt(sos, arr).astype(np.float32)
    mix = float(rng.uniform(0.15, 0.5))
    out = (1.0 - mix) * arr + mix * filtered
    drive = float(rng.uniform(1.0, 1.35))
    out = np.tanh(out * drive).astype(np.float32)
    out, _ = peak_normalize(out, target_peak=0.99)
    meta["backend"] = "scipy_fallback"
    meta["lpf_hz"] = round(cutoff, 1)
    meta["drive"] = round(drive, 2)
    return out, meta


class SerumHost:
    """Headless VST3 host for Serum 2 on Windows (`pedalboard` or `dawdreamer`)."""

    def __init__(
        self,
        vst_path: Path | str,
        sample_rate: int = 44100,
        backend: SynthBackend = "pedalboard",
        block_size: int = 512,
        plugin_name: str | None = "Serum 2",
    ) -> None:
        self.vst_path = Path(vst_path)
        self.sample_rate = int(sample_rate)
        self.backend: SynthBackend = backend
        self.block_size = int(block_size)
        self.plugin_name = plugin_name

        self._plugin: Any = None
        self._engine: Any = None
        self._init_raw_state: bytes | None = None
        self._param_list: list[VSTParamInfo] = []
        self._name_to_param: dict[str, VSTParamInfo] = {}
        self._norm_name_to_param: dict[str, VSTParamInfo] = {}

        self._load_vst()

    def _load_vst(self) -> None:
        if not self.vst_path.exists():
            raise FileNotFoundError(
                f"Serum 2 VST3 not found at: {self.vst_path}\n"
                "Check SERUM_VST_PATH in your .env file."
            )

        if self.backend == "pedalboard":
            self._load_pedalboard()
        elif self.backend == "dawdreamer":
            self._load_dawdreamer()
        else:
            raise ValueError(f"Unsupported synth backend: {self.backend}")

        self._index_parameters()

    def _load_pedalboard(self) -> None:
        try:
            from pedalboard import load_plugin
        except ImportError as exc:
            raise ImportError(
                "pedalboard is required for SerumHost(backend='pedalboard'). "
                "Install with: pip install pedalboard"
            ) from exc

        if self.plugin_name:
            self._plugin = load_plugin(str(self.vst_path), plugin_name=self.plugin_name)
        else:
            self._plugin = load_plugin(str(self.vst_path))

        if hasattr(self._plugin, "raw_state"):
            try:
                self._init_raw_state = bytes(self._plugin.raw_state)
            except Exception:
                self._init_raw_state = None

    def _load_dawdreamer(self) -> None:
        try:
            import dawdreamer as daw
        except ImportError as exc:
            raise ImportError(
                "dawdreamer is required for SerumHost(backend='dawdreamer'). "
                "Install with: pip install dawdreamer"
            ) from exc

        engine = daw.RenderEngine(self.sample_rate, self.block_size)
        synth = engine.make_plugin_processor("serum2", str(self.vst_path))
        engine.load_graph([(synth, [])])
        self._engine = engine
        self._plugin = synth

    def _index_parameters(self) -> None:
        self._param_list.clear()
        self._name_to_param.clear()
        self._norm_name_to_param.clear()

        if self.backend == "pedalboard":
            for idx, (param_key, param_obj) in enumerate(self._plugin.parameters.items()):
                display_name = getattr(param_obj, "name", None) or str(param_key)
                raw_val = float(getattr(param_obj, "raw_value", 0.0))
                info = VSTParamInfo(
                    index=idx,
                    name=str(param_key),
                    raw_value=raw_val,
                )
                self._param_list.append(info)
                self._name_to_param[str(param_key)] = info
                self._name_to_param[str(display_name)] = info
                self._norm_name_to_param[_normalize_param_key(str(param_key))] = info
                self._norm_name_to_param[_normalize_param_key(str(display_name))] = info
        else:
            desc = self._plugin.get_plugin_parameters_description()
            for item in desc:
                idx = int(item["index"])
                name = str(item["name"])
                val = float(self._plugin.get_parameter(idx))
                info = VSTParamInfo(index=idx, name=name, raw_value=val)
                self._param_list.append(info)
                self._name_to_param[name] = info
                self._norm_name_to_param[_normalize_param_key(name)] = info

    def list_parameters(self) -> list[VSTParamInfo]:
        """Return all exposed VST3 parameters."""
        return list(self._param_list)

    def resolve_param(self, spec: ParamSpec) -> VSTParamInfo:
        """Resolve a `ParamSpec` to an exposed VST3 parameter by index or name."""
        if spec.vst_index is not None:
            if 0 <= spec.vst_index < len(self._param_list):
                return self._param_list[spec.vst_index]
            raise IndexError(
                f"vst_index={spec.vst_index} out of range (0..{len(self._param_list) - 1}) "
                f"for param '{spec.name}'."
            )

        if spec.vst_param_name in self._name_to_param:
            return self._name_to_param[spec.vst_param_name]

        norm_key = _normalize_param_key(spec.vst_param_name)
        if norm_key in self._norm_name_to_param:
            return self._norm_name_to_param[norm_key]

        raise KeyError(
            f"Could not find VST3 parameter '{spec.vst_param_name}' (schema name '{spec.name}'). "
            "Run `python -m src.synth.inspect_vst` to inspect Serum 2's exact parameter names."
        )

    def get_param(self, spec: ParamSpec) -> float:
        """Read a normalized [0.0, 1.0] VST3 parameter value.

        Serum 2 dynamically renames oscillator-mode-specific parameters (e.g. `a_wt_pos`
        disappears when a preset switches Osc A to Granular/Multisample/Spectral mode).
        If a parameter is absent in the current preset's oscillator mode, returns 0.0.
        """
        info = self.resolve_param(spec)
        if self.backend == "pedalboard":
            params = self._plugin.parameters
            if info.name not in params:
                return 0.0
            param_obj = params[info.name]
            return float(np.clip(getattr(param_obj, "raw_value", 0.0), 0.0, 1.0))
        return float(np.clip(self._plugin.get_parameter(info.index), 0.0, 1.0))

    def set_param(self, spec: ParamSpec, value: float) -> None:
        """Write a normalized [0.0, 1.0] VST3 parameter value (no-op if inactive in current mode)."""
        clamped = float(np.clip(value, 0.0, 1.0))
        info = self.resolve_param(spec)
        if self.backend == "pedalboard":
            params = self._plugin.parameters
            if info.name not in params:
                return
            param_obj = params[info.name]
            param_obj.raw_value = clamped
        else:
            self._plugin.set_parameter(info.index, clamped)

    def get_schema_params(self, config: SynthConfig) -> dict[str, float]:
        """Read all parameters defined in `config` as a dict of normalized [0, 1] floats."""
        return {spec.name: self.get_param(spec) for spec in config.parameters}

    def set_schema_params(self, config: SynthConfig, values: dict[str, float]) -> None:
        """Write all provided schema parameters to the loaded Serum 2 instance."""
        for spec in config.parameters:
            if spec.name in values:
                self.set_param(spec, values[spec.name])

    def load_preset_bytes(self, preset_bytes: bytes) -> bool:
        """Load raw `.SerumPreset` bytes directly into Serum 2's VST3 `raw_state`."""
        if self.backend != "pedalboard":
            return False
        if self._init_raw_state is None or not hasattr(self._plugin, "raw_state"):
            return False
        try:
            from src.synth.serum_preset import serumpreset_to_raw_state

            state_bytes = serumpreset_to_raw_state(preset_bytes, self._init_raw_state)
            self._plugin.raw_state = state_bytes
            return True
        except Exception:
            return False

    def export_current_serumpreset_bytes(
        self,
        preset_name: str = "Predicted Bass",
        author: str = "Serum Inverse Synth",
        description: str = "Generated by Serum Inverse Synth",
        sample_rate: int | None = None,
    ) -> bytes:
        """Flush Serum 2's current state and serialize it to DAW-loadable `.SerumPreset` bytes."""
        if self.backend != "pedalboard" or not hasattr(self._plugin, "raw_state"):
            raise RuntimeError(
                "export_current_serumpreset_bytes requires pedalboard backend with raw_state."
            )
        from src.synth.serum_preset import raw_state_to_serumpreset

        sr = int(sample_rate or self.sample_rate)
        self._plugin([], duration=0.05, sample_rate=sr, reset=False)
        raw_state = bytes(self._plugin.raw_state)
        return raw_state_to_serumpreset(
            raw_state,
            preset_name=preset_name,
            author=author,
            description=description,
        )

    def load_preset(self, preset_path: Path | str) -> bool:
        """Load a `.SerumPreset` or `.fxp` preset file into the VST3 instance.

        Returns True if loaded successfully, False if the backend could not parse
        the preset format directly.
        """
        path = Path(preset_path)
        if not path.exists():
            raise FileNotFoundError(f"Preset file not found: {path}")

        if self.backend == "pedalboard":
            suffix = path.suffix.lower()
            if suffix == ".serumpreset":
                return self.load_preset_bytes(path.read_bytes())

            if suffix == ".vstpreset" and hasattr(self._plugin, "load_preset"):
                try:
                    self._plugin.load_preset(str(path))
                    return True
                except Exception:
                    return False

            # Serum 1 `.fxp` files are not natively loadable by Serum 2 VST3 `raw_state`.
            return False

        # dawdreamer supports load_preset for .fxp / .vstpreset
        try:
            self._plugin.load_preset(str(path))
            return True
        except Exception:
            return False

    def render_note(
        self,
        contract: AudioContract | None = None,
        midi_note: int | None = None,
        velocity: int | None = None,
        note_duration_sec: float | None = None,
        total_duration_sec: float | None = None,
        normalize: bool = True,
    ) -> np.ndarray:
        """Render a single MIDI note (default: 2.0s C2 @ 44.1kHz mono) from Serum 2."""
        spec = contract or AudioContract()
        note = spec.target_midi_note if midi_note is None else int(midi_note)
        vel = spec.midi_velocity if velocity is None else int(velocity)
        note_dur = spec.note_duration_sec if note_duration_sec is None else float(note_duration_sec)
        total_dur = spec.duration_sec if total_duration_sec is None else float(total_duration_sec)

        if self.backend == "pedalboard":
            # pedalboard accepts raw MIDI messages as (bytes, timestamp_sec)
            note_on = (bytes([0x90, note & 0x7F, vel & 0x7F]), 0.0)
            note_off = (bytes([0x80, note & 0x7F, 0]), note_dur)
            rendered = self._plugin(
                [note_on, note_off],
                duration=total_dur,
                sample_rate=spec.sample_rate,
                reset=True,
            )
        else:
            self._plugin.clear_midi()
            self._plugin.add_midi_note(note, vel, 0.0, note_dur)
            self._engine.render(total_dur)
            rendered = self._engine.get_audio()

        mono = to_mono_float32(rendered)
        mono = pad_or_trim(mono, spec.num_samples)
        if normalize:
            mono, _ = peak_normalize(mono, target_peak=0.99)
            return validate_dry_one_shot(mono, spec, spec.sample_rate)
        return mono

    def export_preset(
        self,
        output_path: Path | str,
        config: SynthConfig,
        predicted_params: dict[str, float],
        metadata: dict[str, Any] | None = None,
    ) -> Path:
        """Apply predicted parameters to Serum 2 and export preset state + JSON sidecar."""
        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        self.set_schema_params(config, predicted_params)

        # Save native `.SerumPreset` or raw VST3 state if supported
        state_saved = False
        if self.backend == "pedalboard" and hasattr(self._plugin, "raw_state"):
            try:
                # Render a brief block so Serum 2's VST3 processor commits parameter changes into IComponent
                self._plugin([], duration=0.05, sample_rate=config.audio_contract.sample_rate, reset=False)
                raw_state = bytes(self._plugin.raw_state)
                if out_path.suffix.lower() == ".serumpreset":
                    from src.synth.serum_preset import raw_state_to_serumpreset

                    out_bytes = raw_state_to_serumpreset(
                        raw_state,
                        preset_name=out_path.stem,
                    )
                    out_path.write_bytes(out_bytes)
                else:
                    out_path.write_bytes(raw_state)
                state_saved = True
            except Exception:
                state_saved = False
        elif self.backend == "dawdreamer" and hasattr(self._plugin, "save_state"):
            try:
                self._plugin.save_state(str(out_path))
                state_saved = True
            except Exception:
                state_saved = False

        # Always write a human-readable JSON sidecar with exact parameter names/values
        sidecar = out_path.with_suffix(".params.json")
        payload = {
            "instrument": config.instrument,
            "schema_version": config.schema_version,
            "vst_state_saved": state_saved,
            "preset_file": str(out_path),
            "parameters": {k: round(float(v), 6) for k, v in predicted_params.items()},
            "metadata": metadata or {},
        }
        sidecar.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return out_path if state_saved else sidecar
