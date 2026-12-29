"""End-to-end 4-stage inference pipeline for Serum Inverse Synth.

Coordinates:
- Stage 1: Stem extraction (`StemExtractor`, defaulting to `DemucsBassExtractor`)
- Stage 2: Normalization (`BassOneShotNormalizer` -> 2.0s / 44.1kHz / mono / C2 Dry One-Shot)
- Stage 3: Neural parameter prediction (`InverseSynthModel` loaded from `.pt` checkpoint)
- Stage 4: Optional Serum 2 VST3 preset export + A/B preview rendering (`SerumHost`)

CLI usage:
    python -m src.pipeline --input song.wav --checkpoint checkpoints/best.pt --output outputs/pred.SerumPreset
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.audio.normalize import (
    BassOneShotNormalizer,
    DryOneShot,
    PitchBackend,
    PitchShiftMode,
    peak_normalize,
    to_mono_float32,
)
from src.config import (
    AudioContract,
    DEFAULT_CONFIG_PATH,
    EnvSettings,
    ParamSpec,
    SynthConfig,
)
from src.extractors.base import StemExtractor
from src.extractors.demucs_bass import DemucsBassExtractor, load_audio_file
from src.model.acoustic_encoder import AcousticAudioEmbedder
from src.model.ast_encoder import ASTAudioEmbedder, DEFAULT_AST_MODEL_ID
from src.model.clap_encoder import ClapAudioEmbedder, DEFAULT_CLAP_MODEL_ID
from src.synth.host import SerumHost, SynthBackend
from src.synth.preset_index import PresetIndex, PresetMatch


def _write_wav(path: Path, audio: np.ndarray, sample_rate: int) -> None:
    """Write a mono float32 WAV file using soundfile (with SciPy fallback)."""
    try:
        import soundfile as sf

        sf.write(str(path), audio, sample_rate, subtype="PCM_16")
    except ImportError:
        from scipy.io import wavfile

        pcm = (np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16)
        wavfile.write(str(path), sample_rate, pcm)


def _synth_config_from_dict(raw: dict[str, Any]) -> SynthConfig:
    """Reconstruct a `SynthConfig` from a serialized checkpoint `config_dict`."""
    if hasattr(SynthConfig, "from_dict"):
        return SynthConfig.from_dict(raw)  # type: ignore[attr-defined]

    contract_raw = raw.get("audio_contract", {})
    contract = AudioContract(
        sample_rate=int(contract_raw.get("sample_rate", 44100)),
        duration_sec=float(contract_raw.get("duration_sec", 2.0)),
        channels=int(contract_raw.get("channels", 1)),
        target_midi_note=int(contract_raw.get("target_midi_note", 36)),
        target_note_name=str(contract_raw.get("target_note_name", "C2")),
        note_duration_sec=float(contract_raw.get("note_duration_sec", 1.4)),
        midi_velocity=int(contract_raw.get("midi_velocity", 100)),
    )

    params: list[ParamSpec] = []
    for entry in raw.get("parameters", []):
        r = entry.get("range", [0.0, 1.0])
        raw_aw = entry.get("active_when")
        active_when = (
            (str(raw_aw[0]), float(raw_aw[1]))
            if isinstance(raw_aw, (list, tuple)) and len(raw_aw) == 2
            else None
        )
        params.append(
            ParamSpec(
                name=str(entry["name"]),
                vst_param_name=str(entry.get("vst_param_name", entry["name"])),
                type=entry["type"],
                vst_index=entry.get("vst_index"),
                value_range=(float(r[0]), float(r[1])),
                num_classes=entry.get("num_classes"),
                mutation_sigma=float(entry.get("mutation_sigma", 0.2)),
                mutation_prob=float(entry.get("mutation_prob", 0.25)),
                gated_by=entry.get("gated_by"),
                active_when=active_when,
                loss_weight=float(entry.get("loss_weight", 1.0)),
            )
        )

    if not params:
        raise ValueError("Checkpoint config_dict must define at least one parameter.")

    return SynthConfig(
        schema_version=str(raw.get("schema_version", "1.0")),
        instrument=str(raw.get("instrument", "bass")),
        description=str(raw.get("description", "")),
        audio_contract=contract,
        parameters=tuple(params),
        preset_filter_keywords=tuple(
            str(k).lower() for k in raw.get("preset_filter_keywords", [])
        ),
        preset_exclude_keywords=tuple(
            str(k).lower() for k in raw.get("preset_exclude_keywords", [])
        ),
    )


def _import_model_classes() -> tuple[type[Any], type[Any], type[Any]]:
    """Import Stage 3 model classes from `src.model`."""
    try:
        from src.model import AudioEncoder, InverseSynthModel, SerumParamHead

        return AudioEncoder, SerumParamHead, InverseSynthModel
    except ImportError:
        from src.model.encoder import AudioEncoder
        from src.model.head import SerumParamHead
        from src.model.model import InverseSynthModel

        return AudioEncoder, SerumParamHead, InverseSynthModel


def load_inverse_synth_checkpoint(
    checkpoint_path: Path | str,
    device: str | torch.device = "cpu",
    explicit_config: SynthConfig | None = None,
    explicit_config_path: Path | str | None = None,
) -> tuple[Any, SynthConfig]:
    """Load an `InverseSynthModel` and its `SynthConfig` from a `.pt` checkpoint."""
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {ckpt_path}")

    ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    if not isinstance(ckpt, dict) or "model_state_dict" not in ckpt:
        raise ValueError(
            f"Invalid checkpoint format in '{ckpt_path}': expected a dict containing 'model_state_dict'."
        )

    if explicit_config is not None:
        cfg = explicit_config
    elif explicit_config_path is not None:
        cfg = SynthConfig.from_json(explicit_config_path)
    elif "config_dict" in ckpt and isinstance(ckpt["config_dict"], dict):
        cfg = _synth_config_from_dict(ckpt["config_dict"])
    else:
        cfg = SynthConfig.from_json(DEFAULT_CONFIG_PATH)

    model_kwargs = dict(ckpt.get("model_kwargs") or {})
    latent_dim = int(model_kwargs.get("latent_dim", 256))
    hidden_dim = int(model_kwargs.get("hidden_dim", latent_dim))
    condition_dim = int(model_kwargs.get("condition_dim", 0))
    dropout = float(model_kwargs.get("dropout", 0.1))
    conv_dropout = float(model_kwargs.get("conv_dropout", 0.0))
    # Default to 1 when loading older V1 checkpoints that omitted `stem_stride`
    stem_stride = int(model_kwargs.get("stem_stride", 1))
    raw_channels = model_kwargs.get("channels")
    channels = (
        tuple(int(c) for c in raw_channels)
        if raw_channels is not None
        else (32, 64, 128, 256)
    )

    AudioEncoder, SerumParamHead, InverseSynthModel = _import_model_classes()
    encoder = AudioEncoder(
        sample_rate=cfg.audio_contract.sample_rate,
        latent_dim=latent_dim,
        channels=channels,
        stem_stride=stem_stride,
        conv_dropout=conv_dropout,
    )
    head = SerumParamHead(
        config=cfg,
        latent_dim=latent_dim,
        condition_dim=condition_dim,
        hidden_dim=hidden_dim,
        dropout=dropout,
    )
    model = InverseSynthModel(encoder=encoder, head=head, config=cfg)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    return model, cfg


@dataclass
class PipelineResult:
    """Structured output returned by `InverseSynthPipeline.run()`."""

    input_path: Path
    target: str
    predicted_params: dict[str, float]
    preset_path: Path | None
    params_json_path: Path
    normalized_input_wav_path: Path | None
    preview_wav_path: Path | None
    one_shot: DryOneShot
    extracted_stem_wav_path: Path | None = None
    extraction_metadata: dict[str, Any] = field(default_factory=dict)
    normalization_metadata: dict[str, Any] = field(default_factory=dict)
    retrieved_presets: list[dict[str, Any]] = field(default_factory=list)
    retrieval_blend: float | None = None
    refinement_metadata: dict[str, Any] = field(default_factory=dict)


class InverseSynthPipeline:
    """End-to-end 4-stage audio-to-Serum-2 inverse synthesis pipeline."""

    def __init__(
        self,
        checkpoint_path: Path | str | None = None,
        config_path: Path | str | None = None,
        model: Any | None = None,
        config: SynthConfig | None = None,
        extractor: StemExtractor | None = None,
        normalizer: BassOneShotNormalizer | None = None,
        synth_host: SerumHost | None = None,
        vst_path: Path | str | None = None,
        synth_backend: SynthBackend = "pedalboard",
        pitch_backend: PitchBackend = "auto",
        pitch_shift_mode: PitchShiftMode = "resample",
        device: str | None = None,
        enable_synth_export: bool = True,
        preset_index_path: Path | str | None = None,
        retrieval_blend: float = 0.5,
        retrieval_top_k: int = 3,
        retrieval_real_fraction: float = 0.5,
        clap_embedder: ClapAudioEmbedder | None = None,
        ast_embedder: ASTAudioEmbedder | None = None,
        refine_steps: int = 0,
        perceptual_metric: str = "auto",
    ) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path is not None else None
        self.vst_path = Path(vst_path) if vst_path is not None else None
        self.synth_backend: SynthBackend = synth_backend
        self.enable_synth_export = enable_synth_export
        self.refine_steps = max(0, int(refine_steps))
        if perceptual_metric not in ("auto", "ast", "spectral"):
            raise ValueError(
                f"Unsupported perceptual_metric '{perceptual_metric}'. "
                "Expected 'auto', 'ast', or 'spectral'."
            )
        self.perceptual_metric = perceptual_metric
        self.preset_index_path = (
            Path(preset_index_path) if preset_index_path is not None else None
        )
        self.retrieval_blend = float(np.clip(retrieval_blend, 0.0, 1.0))
        self.retrieval_top_k = max(1, int(retrieval_top_k))
        self.retrieval_real_fraction = float(np.clip(retrieval_real_fraction, 0.0, 1.0))
        self.preset_index: PresetIndex | None = (
            PresetIndex.load(self.preset_index_path)
            if self.preset_index_path is not None
            else None
        )
        self._preset_index_embedder: str | None = (
            str(self.preset_index.metadata.get("embedder", "synth"))
            if self.preset_index is not None
            else None
        )
        self._clap_embedder: ClapAudioEmbedder | None = clap_embedder
        self._ast_embedder: ASTAudioEmbedder | None = ast_embedder
        self._acoustic_embedder: AcousticAudioEmbedder | None = None

        pure_external_retrieval = (
            self.preset_index is not None
            and self._preset_index_embedder in ("clap", "acoustic", "ast")
            and self.retrieval_blend == 0.0
        )

        self.config: SynthConfig
        self.model: Any | None

        if model is not None:
            self.model = model
            if config is not None:
                self.config = config
            elif config_path is not None:
                self.config = SynthConfig.from_json(config_path)
            elif hasattr(model, "config") and isinstance(model.config, SynthConfig):
                self.config = model.config
            else:
                self.config = SynthConfig.from_json(DEFAULT_CONFIG_PATH)
        elif self.checkpoint_path is not None:
            self.model, self.config = self._load_checkpoint(
                checkpoint_path=self.checkpoint_path,
                explicit_config=config,
                explicit_config_path=Path(config_path) if config_path is not None else None,
            )
        elif pure_external_retrieval:
            self.model = None
            if config is not None:
                self.config = config
            elif config_path is not None:
                self.config = SynthConfig.from_json(config_path)
            else:
                self.config = SynthConfig.from_json(DEFAULT_CONFIG_PATH)
        else:
            if self.preset_index is not None and self._preset_index_embedder in (
                "clap",
                "acoustic",
                "ast",
            ):
                raise ValueError(
                    "Either `checkpoint_path` or a pre-built `model` must be provided when "
                    "`retrieval_blend > 0.0` (pass `retrieval_blend=0.0` for pure preset "
                    "retrieval without a synth checkpoint)."
                )
            raise ValueError(
                "Either `checkpoint_path` or a pre-built `model` must be provided."
            )

        self._extractor: StemExtractor | None = extractor
        self.normalizer: BassOneShotNormalizer = normalizer or BassOneShotNormalizer(
            contract=self.config.audio_contract,
            pitch_backend=pitch_backend,
            pitch_shift_mode=pitch_shift_mode,
        )
        self._synth_host: SerumHost | None = synth_host

    def _get_acoustic_embedder(self) -> AcousticAudioEmbedder:
        if self._acoustic_embedder is None:
            self._acoustic_embedder = AcousticAudioEmbedder(
                sample_rate=self.config.audio_contract.sample_rate,
                duration_sec=self.config.audio_contract.duration_sec,
            )
        return self._acoustic_embedder

    def _get_clap_embedder(self) -> ClapAudioEmbedder:
        if self._clap_embedder is None:
            model_id = (
                str(self.preset_index.metadata.get("clap_model_id", DEFAULT_CLAP_MODEL_ID))
                if self.preset_index is not None
                else DEFAULT_CLAP_MODEL_ID
            )
            self._clap_embedder = ClapAudioEmbedder(
                model_id=model_id,
                device=self.device,
            )
        return self._clap_embedder

    def _get_ast_embedder(self) -> ASTAudioEmbedder:
        if self._ast_embedder is None:
            model_id = (
                str(self.preset_index.metadata.get("ast_model_id", DEFAULT_AST_MODEL_ID))
                if self.preset_index is not None
                else DEFAULT_AST_MODEL_ID
            )
            self._ast_embedder = ASTAudioEmbedder(
                model_id=model_id,
                device=self.device,
            )
        return self._ast_embedder

    def _load_checkpoint(
        self,
        checkpoint_path: Path,
        explicit_config: SynthConfig | None = None,
        explicit_config_path: Path | None = None,
    ) -> tuple[Any, SynthConfig]:
        return load_inverse_synth_checkpoint(
            checkpoint_path=checkpoint_path,
            device=self.device,
            explicit_config=explicit_config,
            explicit_config_path=explicit_config_path,
        )

    def _decode_model_output(self, out: dict[str, Any]) -> dict[str, float]:
        cont_vals = out["continuous"][0].detach().cpu().tolist()
        cat_logits = out["categorical"]
        cont_index = {
            spec.name: idx for idx, spec in enumerate(self.config.continuous_params)
        }
        decoded: dict[str, float] = {}
        for spec in self.config.parameters:
            if spec.type == "continuous":
                decoded[spec.name] = float(cont_vals[cont_index[spec.name]])
            else:
                logits = cat_logits[spec.name][0]
                cls_idx = int(logits.argmax(dim=-1).item())
                decoded[spec.name] = float(spec.class_to_normalized(cls_idx))
        return decoded

    def _blend_params(
        self,
        base_params: dict[str, float],
        predicted_params: dict[str, float],
        blend: float,
    ) -> dict[str, float]:
        alpha = float(np.clip(blend, 0.0, 1.0))
        blended: dict[str, float] = {}
        for spec in self.config.parameters:
            has_pred = spec.name in predicted_params
            has_base = spec.name in base_params
            if not has_pred and not has_base:
                continue
            base_val = float(
                np.clip(base_params[spec.name] if has_base else predicted_params[spec.name], 0.0, 1.0)
            )
            pred_val = float(
                np.clip(predicted_params[spec.name] if has_pred else base_val, 0.0, 1.0)
            )
            if spec.type == "continuous":
                lo, hi = spec.value_range
                val = (1.0 - alpha) * base_val + alpha * pred_val
                blended[spec.name] = float(np.clip(val, lo, hi))
            else:
                blended[spec.name] = pred_val if alpha >= 0.5 else base_val
        return blended

    def _get_extractor(self, target: str) -> StemExtractor:
        if self._extractor is not None:
            return self._extractor

        if target in ("bass", "bass_full"):
            self._extractor = DemucsBassExtractor(device=self.device)
            return self._extractor

        raise ValueError(
            f"No default StemExtractor registered for target='{target}'. "
            "Pass a custom `extractor` (e.g., V2 AudioSepExtractor) to InverseSynthPipeline."
        )

    def _get_synth_host(self) -> SerumHost:
        if self._synth_host is not None:
            return self._synth_host

        env = EnvSettings.from_env()
        resolved_vst = self.vst_path or env.serum_vst_path
        self._synth_host = SerumHost(
            vst_path=resolved_vst,
            sample_rate=self.config.audio_contract.sample_rate,
            backend=self.synth_backend,
            plugin_name=env.serum_plugin_name,
        )
        return self._synth_host

    def run(
        self,
        audio_path: Path | str,
        output_preset_path: Path | str,
        target: str = "bass",
        skip_separation: bool = False,
        render_preview: bool = True,
        start_sec: float | None = None,
        slice_duration_sec: float | None = None,
    ) -> PipelineResult:
        """Run all 4 stages from an input audio file to a predicted Serum 2 preset.

        Args:
            audio_path: Input song/mix or pre-isolated stem audio file.
            output_preset_path: Destination path for the exported `.SerumPreset`
                (a `.params.json` sidecar is always written alongside it).
            target: Target instrument stem (default: `"bass"`).
            skip_separation: If True, bypass Stage 1 stem extraction and treat
                `audio_path` as an already-isolated stem/one-shot.
            render_preview: If True, save the normalized input one-shot WAV and
                (when SerumHost export is enabled) render a 2.0s C2 preview WAV
                for direct A/B comparison.
        """
        in_path = Path(audio_path)
        out_path = Path(output_preset_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        # Stage 1: Stem Extraction
        if skip_separation:
            stem_audio, stem_sr = load_audio_file(in_path)
            extraction_metadata: dict[str, Any] = {
                "skipped": True,
                "source_path": str(in_path),
                "target": target,
            }
        else:
            extractor = self._get_extractor(target)
            extraction = extractor.extract(in_path, target=target)
            stem_audio = extraction.audio
            stem_sr = extraction.sample_rate
            extraction_metadata = dict(extraction.metadata)

        # Stage 2: Normalization -> strict 2.0s / 44.1kHz / mono / C2 Dry One-Shot
        one_shot = self.normalizer.normalize(
            audio=stem_audio,
            sample_rate=stem_sr,
            extra_metadata={"source_path": str(in_path), "target": target},
            start_sec=start_sec,
            slice_duration_sec=slice_duration_sec,
        )

        # Stage 3: Neural Inverse Synth Inference (+ optional Preset Retrieval)
        embedding: np.ndarray | torch.Tensor | None = None
        predicted_params: dict[str, float] = {}
        index_embedder = (
            str(self.preset_index.metadata.get("embedder", "synth"))
            if self.preset_index is not None
            else None
        )

        # Query retrieval directly on untouched `one_shot.audio` (never polyphase-resample
        # the query: resampling shifts fixed formant/comb peaks and speeds up LFOs). Multi-pitch
        # indexing (`--midi-notes 28,32,36`) handles register alignment cleanly without distortion.
        if self.preset_index is not None and index_embedder == "clap":
            clap_embedder = self._get_clap_embedder()
            embedding = clap_embedder.encode(
                [one_shot.audio], sample_rate=one_shot.sample_rate
            )[0]
        elif self.preset_index is not None and index_embedder == "ast":
            ast_embedder = self._get_ast_embedder()
            embedding = ast_embedder.encode(
                [one_shot.audio], sample_rate=one_shot.sample_rate
            )[0]
        elif self.preset_index is not None and index_embedder == "acoustic":
            acoustic_embedder = self._get_acoustic_embedder()
            embedding = acoustic_embedder.encode(
                [one_shot.audio], sample_rate=one_shot.sample_rate
            )[0]

        if self.model is not None:
            audio_tensor = (
                torch.from_numpy(np.asarray(one_shot.audio, dtype=np.float32))
                .unsqueeze(0)
                .to(self.device)
            )
            with torch.no_grad():
                if self.preset_index is not None and index_embedder not in (
                    "clap",
                    "acoustic",
                    "ast",
                ):
                    out = self.model(audio_tensor)
                    if isinstance(out, dict) and "embedding" in out:
                        embedding = out["embedding"][0]
                    elif hasattr(self.model, "encoder"):
                        embedding = self.model.encoder(audio_tensor)[0]

                    if (
                        isinstance(out, dict)
                        and "continuous" in out
                        and "categorical" in out
                    ):
                        raw_pred = self._decode_model_output(out)
                    else:
                        raw_pred = self.model.predict_params(audio_tensor)
                else:
                    raw_pred = self.model.predict_params(audio_tensor)

            predicted_params = {
                str(k): float(np.clip(float(v), 0.0, 1.0)) for k, v in raw_pred.items()
            }

        matches: list[PresetMatch] = []
        retrieved_presets: list[dict[str, Any]] = []
        if self.preset_index is not None and embedding is not None:
            matches = self.preset_index.query(
                embedding,
                top_k=self.retrieval_top_k,
                real_min_fraction=self.retrieval_real_fraction,
            )
            for m in matches:
                entry: dict[str, Any] = {
                    "rank": m.rank,
                    "preset_path": str(m.preset_path),
                    "score": round(float(m.score), 4),
                    "is_hybrid": bool(m.is_hybrid),
                }
                if m.midi_note is not None:
                    entry["matched_midi_note"] = int(m.midi_note)
                retrieved_presets.append(entry)

        # Optional: save raw Stage 1 stem + normalized Stage 2 one-shot WAV for A/B diagnostics
        extracted_stem_wav_path: Path | None = None
        normalized_input_wav_path: Path | None = None
        if render_preview:
            if not skip_separation:
                extracted_stem_wav_path = out_path.with_name(
                    f"{out_path.stem}_extracted_stem.wav"
                )
                stem_mono, _ = peak_normalize(to_mono_float32(stem_audio), target_peak=0.99)
                _write_wav(extracted_stem_wav_path, stem_mono, stem_sr)

            normalized_input_wav_path = out_path.with_name(
                f"{out_path.stem}_input_oneshot.wav"
            )
            _write_wav(
                normalized_input_wav_path,
                one_shot.audio,
                one_shot.sample_rate,
            )

        # Stage 4: Preset Export & Preview Render
        sidecar_path = out_path.with_suffix(".params.json")
        preset_path: Path | None = None
        preview_wav_path: Path | None = None
        final_params: dict[str, float] = predicted_params
        applied_base_preset: str | None = None
        refinement_metadata: dict[str, Any] = {}
        export_metadata: dict[str, Any] = {
            "source_audio": str(in_path),
            "target": target,
            "checkpoint": str(self.checkpoint_path) if self.checkpoint_path else None,
            "extraction": extraction_metadata,
            "normalization": one_shot.metadata,
        }
        if self.preset_index is not None:
            export_metadata["retrieved_presets"] = retrieved_presets
            export_metadata["retrieval_blend"] = self.retrieval_blend
            export_metadata["retrieval_real_fraction"] = self.retrieval_real_fraction
            export_metadata["retrieval_embedder"] = index_embedder
            if index_embedder == "clap":
                export_metadata["clap_model_id"] = str(
                    self.preset_index.metadata.get("clap_model_id", DEFAULT_CLAP_MODEL_ID)
                )
            elif index_embedder == "ast":
                export_metadata["ast_model_id"] = str(
                    self.preset_index.metadata.get("ast_model_id", DEFAULT_AST_MODEL_ID)
                )

        if self.enable_synth_export:
            host = self._get_synth_host()

            # Match Serum 2's playback MIDI note to `one_shot.audio`:
            # - If Stage 2 pitch-shifted `one_shot.audio` to C2, play C2 (target_midi_note).
            # - If Stage 2 left original pitch intact (`pitch_shift_semitones == 0`), play the
            #   detected MIDI note directly so harmonics align with zero resampling artifacts.
            render_midi_note = self.config.audio_contract.target_midi_note
            shift_st = float(one_shot.metadata.get("pitch_shift_semitones") or 0.0)
            det_midi = one_shot.metadata.get("detected_midi")
            det_conf = float(one_shot.metadata.get("pitch_confidence") or 0.0)
            if abs(shift_st) < 1e-3 and det_midi is not None and det_conf >= 0.45:
                render_midi_note = int(np.clip(round(float(det_midi)), 24, 60))
            export_metadata["render_midi_note"] = render_midi_note
            render_note_dur: float = float(self.config.audio_contract.note_duration_sec)
            ref_runner_ups: list[tuple[Path, float, np.ndarray]] = []

            if self.refine_steps > 0:
                from src.synth.refine import refine_preset_audio

                candidate_presets = [
                    m.preset_path for m in matches if m.preset_path.exists()
                ] or None
                use_ast_refinement = self.perceptual_metric == "ast" or (
                    self.perceptual_metric == "auto" and index_embedder == "ast"
                )
                ref_ast = self._get_ast_embedder() if use_ast_refinement else None
                ref_res = refine_preset_audio(
                    host=host,
                    config=self.config,
                    target_audio=one_shot.audio,
                    initial_params=final_params if not candidate_presets else None,
                    candidate_presets=candidate_presets,
                    neural_params=predicted_params or None,
                    blend=self.retrieval_blend,
                    steps=self.refine_steps,
                    render_midi_note=render_midi_note,
                    ast_embedder=ref_ast,
                )
                if ref_res.render_note_duration_sec is not None:
                    render_note_dur = float(ref_res.render_note_duration_sec)
                final_params = ref_res.best_params
                ref_runner_ups = list(ref_res.runner_up_audios)
                best_preset = (
                    Path(ref_res.best_preset_path)
                    if ref_res.best_preset_path is not None
                    else None
                )
                if best_preset is not None:
                    applied_base_preset = str(best_preset)
                    export_metadata["applied_base_preset"] = applied_base_preset
                refinement_metadata = {
                    "metric": ref_res.metric_name,
                    "initial_loss": round(float(ref_res.initial_loss), 6),
                    "final_loss": round(float(ref_res.final_loss), 6),
                    "improvement_pct": round(float(ref_res.improvement_pct), 2),
                    "steps_run": int(ref_res.steps_run),
                    "accepted_steps": int(ref_res.accepted_steps),
                    "render_midi_note": render_midi_note,
                    "render_note_duration_sec": round(render_note_dur, 4),
                    "selected_preset": (
                        str(best_preset) if best_preset is not None else None
                    ),
                    "tournament_rankings": ref_res.phase1_rankings,
                    "extra_params": {
                        k: round(float(v), 6) for k, v in ref_res.extra_params.items()
                    },
                }
                export_metadata["refinement"] = refinement_metadata
            elif matches and matches[0].preset_path.exists():
                top_match = matches[0]
                if host.load_preset(top_match.preset_path):
                    base_params = host.get_schema_params(self.config)
                    if predicted_params and self.retrieval_blend > 0.0:
                        final_params = self._blend_params(
                            base_params=base_params,
                            predicted_params=predicted_params,
                            blend=self.retrieval_blend,
                        )
                    else:
                        final_params = base_params
                    applied_base_preset = str(top_match.preset_path)
                    export_metadata["applied_base_preset"] = applied_base_preset

            export_metadata["render_note_duration_sec"] = round(render_note_dur, 4)

            # Plan runner-up previews ahead of export so `.params.json` records exact file mapping
            retrieval_runner_ups = [
                m
                for m in matches
                if m.preset_path.exists()
                and (applied_base_preset is None or str(m.preset_path) != applied_base_preset)
            ][:2]
            if render_preview:
                if ref_runner_ups:
                    export_metadata["preview_runner_ups"] = [
                        {
                            "preview_rank": idx,
                            "file": out_path.with_name(
                                f"{out_path.stem}_preview_rank{idx}.wav"
                            ).name,
                            "preset_path": str(r_path),
                            "loss": round(float(r_loss), 6),
                        }
                        for idx, (r_path, r_loss, _r_audio) in enumerate(
                            ref_runner_ups[:2], start=2
                        )
                    ]
                elif retrieval_runner_ups:
                    export_metadata["preview_runner_ups"] = [
                        {
                            "preview_rank": idx,
                            "file": out_path.with_name(
                                f"{out_path.stem}_preview_rank{idx}.wav"
                            ).name,
                            "preset_path": str(alt_match.preset_path),
                            "retrieval_rank": int(alt_match.rank),
                            "score": round(float(alt_match.score), 4),
                        }
                        for idx, alt_match in enumerate(retrieval_runner_ups, start=2)
                    ]

            exported = host.export_preset(
                output_path=out_path,
                config=self.config,
                predicted_params=final_params,
                metadata=export_metadata,
            )
            if exported == out_path and out_path.exists():
                preset_path = out_path

            if render_preview:
                try:
                    preview_audio = host.render_note(
                        contract=self.config.audio_contract,
                        midi_note=render_midi_note,
                        note_duration_sec=render_note_dur,
                        normalize=True,
                    )
                except TypeError:
                    preview_audio = host.render_note(
                        contract=self.config.audio_contract,
                        midi_note=render_midi_note,
                        normalize=True,
                    )
                preview_wav_path = out_path.with_name(f"{out_path.stem}_preview.wav")
                _write_wav(
                    preview_wav_path,
                    preview_audio,
                    self.config.audio_contract.sample_rate,
                )
                # Write up to 2 distinct non-winning runner-up previews:
                # Prefer actual Phase 1b/Phase 1 tournament runner-ups when refinement ran.
                if ref_runner_ups:
                    for alt_idx, (_r_path, _r_loss, r_audio) in enumerate(
                        ref_runner_ups[:2], start=2
                    ):
                        alt_wav = out_path.with_name(
                            f"{out_path.stem}_preview_rank{alt_idx}.wav"
                        )
                        _write_wav(
                            alt_wav,
                            r_audio,
                            self.config.audio_contract.sample_rate,
                        )
                else:
                    for alt_idx, alt_match in enumerate(retrieval_runner_ups, start=2):
                        if host.load_preset(alt_match.preset_path):
                            if predicted_params and self.retrieval_blend > 0.0:
                                alt_base = host.get_schema_params(self.config)
                                alt_params = self._blend_params(
                                    base_params=alt_base,
                                    predicted_params=predicted_params,
                                    blend=self.retrieval_blend,
                                )
                                host.set_schema_params(self.config, alt_params)
                            try:
                                alt_audio = host.render_note(
                                    contract=self.config.audio_contract,
                                    midi_note=render_midi_note,
                                    note_duration_sec=render_note_dur,
                                    normalize=True,
                                )
                            except TypeError:
                                alt_audio = host.render_note(
                                    contract=self.config.audio_contract,
                                    midi_note=render_midi_note,
                                    normalize=True,
                                )
                            alt_wav = out_path.with_name(
                                f"{out_path.stem}_preview_rank{alt_idx}.wav"
                            )
                            _write_wav(
                                alt_wav,
                                alt_audio,
                                self.config.audio_contract.sample_rate,
                            )
        else:
            payload = {
                "instrument": self.config.instrument,
                "schema_version": self.config.schema_version,
                "vst_state_saved": False,
                "preset_file": str(out_path),
                "parameters": {k: round(float(v), 6) for k, v in final_params.items()},
                "metadata": export_metadata,
            }
            sidecar_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

        return PipelineResult(
            input_path=in_path,
            target=target,
            predicted_params=final_params,
            preset_path=preset_path,
            params_json_path=sidecar_path,
            normalized_input_wav_path=normalized_input_wav_path,
            preview_wav_path=preview_wav_path,
            one_shot=one_shot,
            extracted_stem_wav_path=extracted_stem_wav_path,
            extraction_metadata=extraction_metadata,
            normalization_metadata=dict(one_shot.metadata),
            retrieved_presets=retrieved_presets,
            retrieval_blend=self.retrieval_blend if self.preset_index is not None else None,
            refinement_metadata=refinement_metadata,
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run end-to-end audio-to-Serum-2 inverse synthesis."
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Path to input audio file (full mix or pre-isolated stem).",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help=(
            "Path to trained InverseSynthModel `.pt` checkpoint "
            "(optional when using a CLAP `--preset-index` with `--blend 0.0`)."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output preset path (e.g. outputs/pred.SerumPreset).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional explicit parameter schema JSON (defaults to checkpoint config_dict).",
    )
    parser.add_argument(
        "--target",
        type=str,
        default="bass",
        help="Target instrument stem to extract (default: bass).",
    )
    parser.add_argument(
        "--skip-separation",
        action="store_true",
        help="Skip Stage 1 stem separation (use when input is already an isolated bass stem/one-shot).",
    )
    parser.add_argument(
        "--no-preview",
        action="store_true",
        help="Disable saving normalized input one-shot WAV and rendered preview WAV.",
    )
    parser.add_argument(
        "--no-vst",
        action="store_true",
        help="Skip Stage 4 Serum 2 VST3 hosting and only write the `.params.json` sidecar.",
    )
    parser.add_argument(
        "--vst-path",
        type=Path,
        default=None,
        help="Optional override path to Serum2.vst3 (defaults to SERUM_VST_PATH from .env).",
    )
    parser.add_argument(
        "--backend",
        choices=["pedalboard", "dawdreamer"],
        default="pedalboard",
        help="VST3 host backend for Stage 4 export/preview.",
    )
    parser.add_argument(
        "--pitch-backend",
        choices=["auto", "basic-pitch", "crepe", "pyin", "autocorr"],
        default="auto",
        help="Stage 2 pitch detection backend.",
    )
    parser.add_argument(
        "--pitch-shift-mode",
        choices=["resample", "none", "phase_vocoder"],
        default="resample",
        help="Stage 2 pitch-shift method (default: resample; avoids phase-vocoder smearing on bass).",
    )
    parser.add_argument(
        "--no-pitch-shift",
        action="store_true",
        help="Shortcut for --pitch-shift-mode none (keep original pitch untouched).",
    )
    parser.add_argument(
        "--start-sec",
        type=float,
        default=None,
        help="Optional manual slice start time in seconds (overrides automatic note slicing).",
    )
    parser.add_argument(
        "--slice-duration",
        type=float,
        default=None,
        help="Optional manual slice duration in seconds (used with --start-sec, max 2.0s).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Torch device override (e.g. 'cuda' or 'cpu').",
    )
    parser.add_argument(
        "--preset-index",
        type=Path,
        default=None,
        help="Optional PresetIndex `.npz` path for preset retrieval + knob refinement.",
    )
    parser.add_argument(
        "--blend",
        type=float,
        default=0.5,
        help="Retrieval knob blend factor: 0.0 = pure retrieved preset, 1.0 = full predicted override (default: 0.5).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Number of top matching presets to retrieve (default: 12 when --refine-steps > 0, else 3).",
    )
    parser.add_argument(
        "--real-preset-fraction",
        type=float,
        default=0.5,
        help="Minimum fraction of top-K slots reserved for real human-designed presets vs HYB_* hybrids (0.0-1.0; 1.0 = real only; default: 0.5).",
    )
    parser.add_argument(
        "--refine-steps",
        type=int,
        default=0,
        help="Closed-loop Serum-in-the-Loop spectral/perceptual refinement steps (e.g. 50-80; default: 0/disabled).",
    )
    parser.add_argument(
        "--perceptual-metric",
        choices=["auto", "ast", "spectral"],
        default="auto",
        help="Refinement objective: 'auto' (uses AST+spectral when --preset-index is AST, else spectral), 'ast', or 'spectral'.",
    )
    args = parser.parse_args(argv)

    if args.checkpoint is None and args.preset_index is None:
        parser.error(
            "--checkpoint is required unless using an AST/acoustic/CLAP --preset-index with --blend 0.0."
        )

    shift_mode: PitchShiftMode = "none" if args.no_pitch_shift else args.pitch_shift_mode
    resolved_top_k = (
        int(args.top_k)
        if args.top_k is not None
        else (12 if args.refine_steps > 0 else 3)
    )
    pipeline = InverseSynthPipeline(
        checkpoint_path=args.checkpoint,
        config_path=args.config,
        vst_path=args.vst_path,
        synth_backend=args.backend,
        pitch_backend=args.pitch_backend,
        pitch_shift_mode=shift_mode,
        device=args.device,
        enable_synth_export=not args.no_vst,
        preset_index_path=args.preset_index,
        retrieval_blend=args.blend,
        retrieval_top_k=resolved_top_k,
        retrieval_real_fraction=args.real_preset_fraction,
        refine_steps=args.refine_steps,
        perceptual_metric=args.perceptual_metric,
    )
    result = pipeline.run(
        audio_path=args.input,
        output_preset_path=args.output,
        target=args.target,
        skip_separation=args.skip_separation,
        render_preview=not args.no_preview,
        start_sec=args.start_sec,
        slice_duration_sec=args.slice_duration,
    )

    print(f"Predicted {len(result.predicted_params)} Serum 2 parameters for '{result.input_path.name}'.")
    print(f"  Params JSON : {result.params_json_path}")
    if result.preset_path is not None:
        print(f"  VST Preset  : {result.preset_path}")
    if result.retrieved_presets:
        shown = result.retrieved_presets[:5]
        for item in shown:
            print(
                f"  Rank {item['rank']} Preset: {Path(item['preset_path']).name} "
                f"(score={item['score']:.4f}, blend={result.retrieval_blend})"
            )
        if len(result.retrieved_presets) > len(shown):
            print(f"  ... (+{len(result.retrieved_presets) - len(shown)} more candidates auditioned)")
    if result.refinement_metadata:
        rm = result.refinement_metadata
        selected = rm.get("selected_preset")
        selected_str = f", preset={Path(selected).name}" if selected else ""
        metric_str = f" [{rm['metric']}]" if rm.get("metric") else ""
        print(
            f"  Refinement  : loss {rm['initial_loss']:.4f} -> {rm['final_loss']:.4f}{metric_str} "
            f"({rm['improvement_pct']:.1f}% improved, "
            f"{rm['accepted_steps']}/{rm['steps_run']} accepted{selected_str})"
        )
        rankings = rm.get("tournament_rankings") or []
        if rankings:
            for r_idx, rk in enumerate(rankings[:3], start=1):
                ret_tag = f"ret#{rk['retrieval_rank']}" if rk.get("retrieval_rank") else "?"
                print(
                    f"  Finalist #{r_idx} : {Path(rk['preset_path']).name} "
                    f"({ret_tag}, {rk['variant']}, p1={rk['phase1_loss']:.4f} -> final={rk['final_loss']:.4f})"
                )
    if result.extracted_stem_wav_path is not None:
        print(f"  Stage 1 Stem: {result.extracted_stem_wav_path}")
    if result.normalized_input_wav_path is not None:
        print(f"  Input 1-Shot: {result.normalized_input_wav_path}")
    if result.preview_wav_path is not None:
        print(f"  Preview WAV : {result.preview_wav_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
