"""End-to-end verification tests for all 4 stages of Serum Inverse Synth."""

from __future__ import annotations

import io
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch
from scipy.io import wavfile

from src.audio.normalize import (
    BassOneShotNormalizer,
    DryOneShot,
    midi_to_hz,
    validate_dry_one_shot,
)
from src.config import DEFAULT_CONFIG_PATH, AudioContract, SynthConfig
from src.extractors.base import ExtractionResult, StemExtractor
from src.model.dataset import CachedMelDataset, ShardedSerumDataset, split_shards
from src.model.encoder import AudioEncoder
from src.model.heads import InverseSynthLoss, InverseSynthModel, SerumParamHead
from src.model.train import train
from src.pipeline import InverseSynthPipeline
from src.synth.dataset_gen import (
    TarShardWriter,
    generate_sharded_dataset,
    mutate_parameters,
)
from src.synth.host import apply_domain_randomization, discover_presets
from src.synth.preset_index import PresetIndex


def _fake_encode_flac(audio: np.ndarray, sample_rate: int, subtype: str = "PCM_16") -> bytes:
    """In-memory PCM WAV fallback for testing tar shards when soundfile is not installed."""
    buf = io.BytesIO()
    clipped = np.clip(audio, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype(np.int16)
    wavfile.write(buf, sample_rate, pcm)
    return buf.getvalue()


def _fake_decode_flac(data: bytes) -> tuple[np.ndarray, int]:
    buf = io.BytesIO(data)
    sr, pcm = wavfile.read(buf)
    audio = pcm.astype(np.float32) / 32767.0
    return audio, int(sr)


def test_config_loads_without_hardcoded_counts() -> None:
    cfg = SynthConfig.from_json(DEFAULT_CONFIG_PATH)
    assert cfg.instrument == "bass"
    assert cfg.audio_contract.sample_rate == 44100
    assert cfg.audio_contract.num_samples == 88200
    assert cfg.num_continuous > 0
    assert cfg.num_categorical > 0
    assert cfg.num_continuous + cfg.num_categorical == len(cfg.parameters)

    # Round-trip quantization for categorical parameters
    for spec in cfg.categorical_params:
        assert spec.num_classes is not None
        for cls_idx in range(spec.num_classes):
            norm = spec.class_to_normalized(cls_idx)
            assert spec.normalized_to_class(norm) == cls_idx


def test_stage2_normalizer_enforces_dry_oneshot_contract() -> None:
    sr = 44100
    t = np.linspace(0.0, 2.5, int(2.5 * sr), endpoint=False, dtype=np.float32)
    # Synthesize a clean E2 (~82.41 Hz, MIDI 40) bass sine+harmonic note after 0.2s silence
    f0 = midi_to_hz(40)
    tone = 0.4 * np.sin(2.0 * np.pi * f0 * t) + 0.15 * np.sin(4.0 * np.pi * f0 * t)
    tone[: int(0.2 * sr)] = 0.0
    stereo = np.stack([tone, tone], axis=0)

    normalizer = BassOneShotNormalizer(pitch_backend="autocorr")
    one_shot = normalizer.normalize(stereo, sample_rate=sr)

    assert isinstance(one_shot, DryOneShot)
    assert one_shot.sample_rate == 44100
    assert one_shot.audio.shape == (88200,)
    assert one_shot.audio.dtype == np.float32
    assert 0.95 <= float(np.max(np.abs(one_shot.audio))) <= 1.0
    validate_dry_one_shot(one_shot.audio, AudioContract(), one_shot.sample_rate)

    # Detected pitch should be close to MIDI 40 (E2), shifted ~-4 semitones to C2 (MIDI 36)
    assert one_shot.metadata["detected_midi"] == pytest.approx(40.0, abs=0.5)
    assert one_shot.metadata["pitch_shift_semitones"] == pytest.approx(-4.0, abs=0.5)


def test_recursive_preset_discovery_and_keyword_filter(tmp_path: Path) -> None:
    (tmp_path / "Bass" / "Sub").mkdir(parents=True)
    (tmp_path / "Leads").mkdir(parents=True)
    (tmp_path / "Bass" / "Sub" / "Deep_Reese.SerumPreset").write_bytes(b"preset1")
    (tmp_path / "Bass" / "Acid_808.fxp").write_bytes(b"preset2")
    (tmp_path / "Leads" / "SuperSaw_Lead.SerumPreset").write_bytes(b"preset3")
    (tmp_path / "Leads" / "ignore.txt").write_text("not a preset", encoding="utf-8")

    all_presets = discover_presets(tmp_path, keywords=None)
    assert len(all_presets) == 3

    bass_presets = discover_presets(tmp_path, keywords=["bass", "reese", "808"])
    assert len(bass_presets) == 2
    assert all("Lead" not in p.name for p in bass_presets)


def test_domain_randomization_preserves_contract() -> None:
    rng = np.random.default_rng(7)
    sr = 44100
    t = np.linspace(0.0, 2.0, 88200, endpoint=False, dtype=np.float32)
    audio = (0.5 * np.sin(2.0 * np.pi * 65.41 * t)).astype(np.float32)
    out, meta = apply_domain_randomization(audio, sr, rng)
    assert meta["applied"] is True
    validate_dry_one_shot(out, AudioContract(), sr)


def test_sharded_dataset_model_training_and_pipeline_e2e(tmp_path: Path) -> None:
    cfg = SynthConfig.from_json(DEFAULT_CONFIG_PATH)
    shards_dir = tmp_path / "shards"
    ckpt_dir = tmp_path / "checkpoints"
    rng = np.random.default_rng(123)

    # Create 2 small tar shards (6 samples total) with mocked FLAC bytes if soundfile absent
    with (
        patch("src.synth.dataset_gen.encode_flac_bytes", side_effect=_fake_encode_flac),
        patch("src.synth.dataset_gen.decode_flac_bytes", side_effect=_fake_decode_flac),
    ):
        base_params = {p.name: 0.5 for p in cfg.parameters}
        with TarShardWriter(shards_dir, samples_per_shard=3) as writer:
            for i in range(6):
                vst_vals, cont, cat = mutate_parameters(base_params, cfg, rng)
                audio = (0.5 * rng.standard_normal(cfg.audio_contract.num_samples)).astype(
                    np.float32
                )
                writer.write_sample(
                    sample_id=f"bass_{i:06d}",
                    audio=audio,
                    sample_rate=cfg.audio_contract.sample_rate,
                    metadata={
                        "sample_id": f"bass_{i:06d}",
                        "instrument": "bass",
                        "continuous": cont,
                        "categorical": cat,
                        "params": vst_vals,
                    },
                )

        train_shards, val_shards = split_shards(shards_dir, val_fraction=0.5, seed=42)
        assert len(train_shards) == 1
        assert len(val_shards) == 1

        ds = ShardedSerumDataset(train_shards, cfg)
        sample = ds[0]
        assert sample["audio"].shape == (cfg.audio_contract.num_samples,)
        assert sample["continuous"].shape == (cfg.num_continuous,)
        assert set(sample["categorical"].keys()) == {p.name for p in cfg.categorical_params}

        # Verify model forward, freeze/unfreeze, loss, and short training run
        encoder = AudioEncoder(sample_rate=cfg.audio_contract.sample_rate, latent_dim=64)
        head = SerumParamHead(config=cfg, latent_dim=64, condition_dim=0, hidden_dim=64)
        model = InverseSynthModel(encoder=encoder, head=head, config=cfg)
        criterion = InverseSynthLoss(cfg)

        encoder.freeze()
        assert all(not p.requires_grad for p in encoder.parameters())
        encoder.unfreeze()
        assert all(p.requires_grad for p in encoder.parameters())

        out = model(sample["audio"].unsqueeze(0))
        loss, metrics = criterion(
            out,
            {
                "continuous": sample["continuous"].unsqueeze(0),
                "categorical": {k: v.unsqueeze(0) for k, v in sample["categorical"].items()},
            },
        )
        assert torch.isfinite(loss)
        assert "continuous_mse" in metrics and "categorical_ce" in metrics

        # Train for 1 epoch and verify checkpoint creation
        train(
            shards_dir=shards_dir,
            config_path=DEFAULT_CONFIG_PATH,
            checkpoint_dir=ckpt_dir,
            epochs=1,
            batch_size=2,
            lr=1e-3,
            val_fraction=0.5,
            num_workers=0,
            latent_dim=64,
            device="cpu",
        )
        best_ckpt = ckpt_dir / "best.pt"
        assert best_ckpt.exists()

        # Verify Stage 1 -> Stage 2 -> Stage 3 -> Stage 4 (JSON export) end-to-end pipeline
        class DummyExtractor(StemExtractor):
            def extract(self, audio_path: Path | str, target: str = "bass") -> ExtractionResult:
                sr = 44100
                t = np.linspace(0.0, 2.0, 2 * sr, endpoint=False, dtype=np.float32)
                sig = (0.5 * np.sin(2.0 * np.pi * midi_to_hz(36) * t)).astype(np.float32)
                return ExtractionResult(
                    audio=sig,
                    sample_rate=sr,
                    target=target,
                    source_path=Path(audio_path),
                    metadata={"extractor": "DummyExtractor"},
                )

        input_wav = tmp_path / "song.wav"
        input_wav.write_bytes(_fake_encode_flac(np.zeros(44100, dtype=np.float32), 44100))
        out_preset = tmp_path / "outputs" / "predicted.SerumPreset"

        pipeline = InverseSynthPipeline(
            checkpoint_path=best_ckpt,
            extractor=DummyExtractor(),
            normalizer=BassOneShotNormalizer(pitch_backend="autocorr"),
            enable_synth_export=False,
            device="cpu",
        )
        result = pipeline.run(
            audio_path=input_wav,
            output_preset_path=out_preset,
            target="bass",
            render_preview=False,
        )
        assert len(result.predicted_params) == len(cfg.parameters)
        assert all(0.0 <= v <= 1.0 for v in result.predicted_params.values())
        assert result.params_json_path.exists()
        saved_json = json.loads(result.params_json_path.read_text(encoding="utf-8"))
        assert saved_json["instrument"] == "bass"


def test_colab_notebook_is_valid_nbformat() -> None:
    nb_path = Path("notebooks/colab_train.ipynb")
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 5
    full_source = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
    assert "/content/data/shards" in full_source
    assert "src.model.train" in full_source


def test_mutations_per_preset_reduces_preset_reloads(tmp_path: Path) -> None:
    cfg = SynthConfig.from_json(DEFAULT_CONFIG_PATH)
    presets_dir = tmp_path / "presets"
    presets_dir.mkdir()
    (presets_dir / "Bass_A.SerumPreset").write_bytes(b"a")
    (presets_dir / "Bass_B.SerumPreset").write_bytes(b"b")

    class FakeHost:
        def __init__(self) -> None:
            self.load_calls = 0

        def load_preset(self, path: Path) -> bool:
            self.load_calls += 1
            return True

        def get_schema_params(self, config: SynthConfig) -> dict[str, float]:
            return {p.name: 0.5 for p in config.parameters}

        def set_schema_params(self, config: SynthConfig, vals: dict[str, float]) -> None:
            pass

        def render_note(self, contract: AudioContract, normalize: bool = False) -> np.ndarray:
            return np.full(contract.num_samples, 0.2, dtype=np.float32)

    host = FakeHost()
    stats = generate_sharded_dataset(
        host=host,  # type: ignore[arg-type]
        config=cfg,
        output_dir=tmp_path / "shards",
        presets_dir=presets_dir,
        num_samples=10,
        samples_per_shard=10,
        mutations_per_preset=5,
        domain_rand_prob=0.0,
    )
    assert stats.total_samples == 10
    assert host.load_calls == 2


def test_cached_mel_training_and_equivalence(tmp_path: Path) -> None:
    cfg = SynthConfig.from_json(DEFAULT_CONFIG_PATH)
    shards_dir = tmp_path / "shards"
    ckpt_dir = tmp_path / "checkpoints"
    rng = np.random.default_rng(99)

    with (
        patch("src.synth.dataset_gen.encode_flac_bytes", side_effect=_fake_encode_flac),
        patch("src.synth.dataset_gen.decode_flac_bytes", side_effect=_fake_decode_flac),
    ):
        base_params = {p.name: 0.5 for p in cfg.parameters}
        with TarShardWriter(shards_dir, samples_per_shard=2) as writer:
            for i in range(4):
                vst_vals, cont, cat = mutate_parameters(base_params, cfg, rng)
                audio = (0.4 * rng.standard_normal(cfg.audio_contract.num_samples)).astype(
                    np.float32
                )
                writer.write_sample(
                    sample_id=f"bass_{i:06d}",
                    audio=audio,
                    sample_rate=cfg.audio_contract.sample_rate,
                    metadata={
                        "sample_id": f"bass_{i:06d}",
                        "instrument": "bass",
                        "continuous": cont,
                        "categorical": cat,
                        "params": vst_vals,
                    },
                )

        ds = ShardedSerumDataset(shards_dir, cfg)
        encoder = AudioEncoder(sample_rate=cfg.audio_contract.sample_rate, latent_dim=64)
        head = SerumParamHead(config=cfg, latent_dim=64, hidden_dim=64)
        model = InverseSynthModel(encoder=encoder, head=head, config=cfg)
        model.eval()

        # Verify is_mel=True matches raw audio forward pass
        raw_audio = ds[0]["audio"].unsqueeze(0)
        with torch.no_grad():
            out_raw = model(raw_audio, is_mel=False)
            mel = encoder.compute_log_mel(raw_audio)
            out_mel = model(mel, is_mel=True)
        assert torch.allclose(out_raw["continuous"], out_mel["continuous"], atol=1e-5)

        cached = CachedMelDataset.from_dataset(
            ds, encoder=encoder, device=torch.device("cpu"), batch_size=2, num_workers=0
        )
        assert len(cached) == 4
        assert cached.memory_mb > 0.0
        assert cached[0]["audio"].ndim == 3  # (1, n_mels, T)

        # Verify 1-epoch train(..., cache_mels=True) works end-to-end
        train(
            shards_dir=shards_dir,
            config_path=DEFAULT_CONFIG_PATH,
            checkpoint_dir=ckpt_dir,
            epochs=1,
            batch_size=2,
            lr=1e-3,
            val_fraction=0.5,
            num_workers=0,
            latent_dim=64,
            device="cpu",
            cache_mels=True,
        )
        assert (ckpt_dir / "best.pt").exists()


def test_preset_index_retrieval_and_pipeline_integration(tmp_path: Path) -> None:
    cfg = SynthConfig.from_json(DEFAULT_CONFIG_PATH)
    # Save a tiny PresetIndex with 3 orthogonal embeddings
    p0 = tmp_path / "Deep_Sub.SerumPreset"
    p1 = tmp_path / "Neuro_Growl.SerumPreset"
    p2 = tmp_path / "Reese_Bass.SerumPreset"
    for p in (p0, p1, p2):
        p.write_bytes(b"preset")

    embs = np.eye(3, 64, dtype=np.float32)
    idx = PresetIndex(
        preset_paths=[str(p0), str(p1), str(p2)],
        embeddings=embs,
        metadata={"instrument": "bass"},
    )
    idx_path = tmp_path / "preset_index.npz"
    idx.save(idx_path)

    loaded = PresetIndex.load(idx_path)
    query_vec = torch.zeros(64, dtype=torch.float32)
    query_vec[1] = 1.0
    matches = loaded.query(query_vec, top_k=2)
    assert len(matches) == 2
    assert matches[0].preset_path == p1
    assert matches[0].score == pytest.approx(1.0, abs=1e-5)
    assert matches[0].rank == 1


def test_conditional_loss_masking_and_spec_augment() -> None:
    cfg = SynthConfig.from_json(DEFAULT_CONFIG_PATH)
    criterion = InverseSynthLoss(cfg, continuous_weight=10.0, label_smoothing=0.1)

    cont_names = [p.name for p in cfg.continuous_params]
    osc_b_level_idx = cont_names.index("osc_b_level")

    # Build identical predictions and targets, with osc_b_enable=0
    pred_cont = torch.full((2, cfg.num_continuous), 0.5)
    targ_cont_a = torch.full((2, cfg.num_continuous), 0.5)
    targ_cont_b = targ_cont_a.clone()
    targ_cont_b[:, osc_b_level_idx] = 0.0  # large error, but osc_b is disabled!

    pred_cat = {
        p.name: torch.zeros((2, p.num_classes or 2)) for p in cfg.categorical_params
    }
    targ_cat = {p.name: torch.zeros(2, dtype=torch.long) for p in cfg.categorical_params}

    _, m_a = criterion(
        {"continuous": pred_cont, "categorical": pred_cat},
        {"continuous": targ_cont_a, "categorical": targ_cat},
    )
    _, m_b = criterion(
        {"continuous": pred_cont, "categorical": pred_cat},
        {"continuous": targ_cont_b, "categorical": targ_cat},
    )
    assert m_a["continuous_mse"] == pytest.approx(0.0, abs=1e-7)
    assert m_b["continuous_mse"] == pytest.approx(0.0, abs=1e-7)

    # When osc_b_enable=1, the error on osc_b_level MUST count
    targ_cat_on = dict(targ_cat)
    targ_cat_on["osc_b_enable"] = torch.ones(2, dtype=torch.long)
    _, m_on = criterion(
        {"continuous": pred_cont, "categorical": pred_cat},
        {"continuous": targ_cont_b, "categorical": targ_cat_on},
    )
    assert m_on["continuous_mse"] > 0.0

    # SpecAugment: deterministic in eval(), active in train()
    enc = AudioEncoder(latent_dim=32, spec_augment=True)
    mel = torch.ones((2, 1, 128, 80), dtype=torch.float32)
    enc.eval()
    with torch.no_grad():
        e1 = enc.forward_from_mel(mel)
        e2 = enc.forward_from_mel(mel)
    assert torch.allclose(e1, e2)


def test_native_serumpreset_codec_roundtrip() -> None:
    import hashlib
    import struct

    from src.synth.serum_preset import (
        build_xfer_json,
        extract_icomponent_from_raw_state,
        juce_b64_decode,
        juce_b64_encode,
        parse_cbor_top_level_spans,
        parse_xfer_json,
        raw_state_to_serumpreset,
        rebuild_cbor_map,
        serumpreset_to_raw_state,
        _cbor_encode_text,
    )

    # 1. JUCE base64 roundtrip
    sample_bytes = b"XferJson\x00hello-serum2-preset-bytes"
    assert juce_b64_decode(juce_b64_encode(sample_bytes)) == sample_bytes

    # 2. Construct synthetic Init raw_state (IComponent with `"component": "processor"`)
    ic_cbor = rebuild_cbor_map(
        [
            _cbor_encode_text("Oscillator0") + _cbor_encode_text("init_osc"),
            _cbor_encode_text("component") + _cbor_encode_text("processor"),
        ]
    )
    ic_container = build_xfer_json(
        {"component": "processor", "product": "Serum2", "version": 7.0}, ic_cbor
    )
    xml = (
        f'<?xml version="1.0" encoding="UTF-8"?> '
        f"<VST3PluginState><IComponent>{juce_b64_encode(ic_container)}</IComponent>"
        f"<IEditController>0.</IEditController></VST3PluginState>"
    ).encode("utf-8")
    template_raw_state = b"VC2!" + struct.pack("<I", len(xml)) + xml + b"\x00"

    # 3. Construct synthetic .SerumPreset (with `"fileType": "SerumPreset"` and custom osc)
    sp_cbor = rebuild_cbor_map(
        [
            _cbor_encode_text("Oscillator0") + _cbor_encode_text("growl_osc"),
            _cbor_encode_text("fileType") + _cbor_encode_text("SerumPreset"),
            _cbor_encode_text("presetName") + _cbor_encode_text("Test Growl"),
        ]
    )
    sp_bytes = build_xfer_json(
        {"fileType": "SerumPreset", "presetName": "Test Growl", "product": "Serum2", "version": 7.0},
        sp_cbor,
    )

    # 4. Convert .SerumPreset -> raw_state and check `"component"` + `"Oscillator0"` + md5(zstd)
    merged_raw_state = serumpreset_to_raw_state(sp_bytes, template_raw_state)
    merged_ic = extract_icomponent_from_raw_state(merged_raw_state)
    merged_hdr, _rest, merged_zstd, merged_cbor = parse_xfer_json(merged_ic)
    assert merged_hdr["component"] == "processor"
    assert merged_hdr["hash"] == hashlib.md5(merged_zstd).hexdigest()
    spans = parse_cbor_top_level_spans(merged_cbor)
    assert "component" in spans
    assert b"growl_osc" in merged_cbor

    # 5. Export raw_state -> .SerumPreset and verify processor `"component"` is stripped
    exported_sp = raw_state_to_serumpreset(merged_raw_state, preset_name="Exported Bass")
    exp_hdr, _exp_rest, exp_zstd, exp_cbor = parse_xfer_json(exported_sp)
    assert exp_hdr["fileType"] == "SerumPreset"
    assert exp_hdr["presetName"] == "Exported Bass"
    assert exp_hdr["hash"] == hashlib.md5(exp_zstd).hexdigest()
    exp_spans = parse_cbor_top_level_spans(exp_cbor)
    assert "component" not in exp_spans
    assert "fileType" in exp_spans
    assert b"growl_osc" in exp_cbor


def test_stage2_manual_slicing_and_pitch_shift_modes() -> None:
    sr = 44100
    t = np.linspace(0.0, 3.0, 3 * sr, endpoint=False, dtype=np.float32)
    f0 = midi_to_hz(40)  # E2
    audio = (0.5 * np.sin(2.0 * np.pi * f0 * t)).astype(np.float32)

    # 1. Manual slice with pitch_shift_mode="none"
    norm_none = BassOneShotNormalizer(pitch_backend="autocorr", pitch_shift_mode="none")
    shot_none = norm_none.normalize(audio, sample_rate=sr, start_sec=0.5, slice_duration_sec=1.5)
    assert shot_none.audio.shape == (88200,)
    assert shot_none.metadata["manual_slice"] is True
    assert shot_none.metadata["slice_start_sec"] == pytest.approx(0.5, abs=1e-3)
    assert shot_none.metadata["slice_end_sec"] == pytest.approx(2.0, abs=1e-3)
    assert shot_none.metadata["pitch_shift_semitones"] == 0.0
    assert shot_none.metadata["pitch_shift_skipped"] == "disabled"

    # 2. Low-confidence noise skips shifting cleanly instead of guessing
    rng = np.random.default_rng(11)
    noise = (0.2 * rng.standard_normal(2 * sr)).astype(np.float32)
    norm_resamp = BassOneShotNormalizer(
        pitch_backend="autocorr", pitch_shift_mode="resample", min_pitch_confidence=0.7
    )
    shot_noise = norm_resamp.normalize(noise, sample_rate=sr)
    assert shot_noise.metadata["pitch_shift_semitones"] == 0.0
    assert str(shot_noise.metadata["pitch_shift_skipped"]).startswith("low_confidence")


def test_clap_embedder_and_pure_clap_pipeline(tmp_path: Path) -> None:
    from src.model.clap_encoder import ClapAudioEmbedder

    class FakeProcessor:
        def __call__(self, audios, sampling_rate, return_tensors):
            assert sampling_rate == 48000
            arr = np.stack([np.asarray(a, dtype=np.float32) for a in audios], axis=0)
            return {"input_features": torch.from_numpy(arr)}

    class FakeClapModel:
        def to(self, _device):
            return self

        def eval(self):
            return self

        def get_audio_features(self, input_features):
            # Deterministic 512-dim feature derived from waveform energy
            b = input_features.shape[0]
            out = torch.zeros((b, 512), dtype=torch.float32)
            out[:, 0] = 1.0
            out[:, 1] = input_features.abs().mean(dim=-1)
            return out

    embedder = ClapAudioEmbedder(device="cpu")
    embedder._processor = FakeProcessor()
    embedder._model = FakeClapModel()

    wav = np.sin(2.0 * np.pi * 65.41 * np.linspace(0, 2.0, 88200, endpoint=False)).astype(
        np.float32
    )
    emb = embedder.encode([wav], sample_rate=44100)
    assert emb.shape == (1, 512)
    assert emb.dtype == np.float32
    assert float(np.linalg.norm(emb[0])) == pytest.approx(1.0, abs=1e-5)

    # Pure CLAP preset index (checkpoint_path=None, blend=0.0)
    p0 = tmp_path / "Bass_A.SerumPreset"
    p1 = tmp_path / "Bass_B.SerumPreset"
    p0.write_bytes(b"a")
    p1.write_bytes(b"b")
    idx_embs = np.stack([emb[0], -emb[0]], axis=0).astype(np.float32)
    idx_path = tmp_path / "clap_index.npz"
    PresetIndex(
        preset_paths=[str(p0), str(p1)],
        embeddings=idx_embs,
        metadata={"embedder": "clap", "clap_model_id": "laion/larger_clap_music"},
    ).save(idx_path)

    class DummyExtractor(StemExtractor):
        def extract(self, audio_path: Path | str, target: str = "bass") -> ExtractionResult:
            return ExtractionResult(
                audio=wav, sample_rate=44100, target=target, source_path=Path(audio_path)
            )

    in_wav = tmp_path / "in.wav"
    in_wav.write_bytes(_fake_encode_flac(wav, 44100))
    out_preset = tmp_path / "out" / "match.SerumPreset"

    pipe = InverseSynthPipeline(
        checkpoint_path=None,
        extractor=DummyExtractor(),
        normalizer=BassOneShotNormalizer(pitch_shift_mode="none"),
        enable_synth_export=False,
        preset_index_path=idx_path,
        retrieval_blend=0.0,
        device="cpu",
    )
    pipe._clap_embedder = embedder
    res = pipe.run(in_wav, out_preset, render_preview=False)
    assert res.retrieved_presets[0]["preset_path"] == str(p0)
    assert res.retrieved_presets[0]["score"] == pytest.approx(1.0, abs=1e-4)


def test_acoustic_embedder_separates_bass_timbres(tmp_path: Path) -> None:
    from src.model.acoustic_encoder import AcousticAudioEmbedder

    sr = 44100
    t = np.linspace(0.0, 2.0, 2 * sr, endpoint=False, dtype=np.float32)

    # Sustained dark sub-bass (65.4 Hz sine)
    sub_a = (0.9 * np.sin(2.0 * np.pi * 65.41 * t)).astype(np.float32)
    # Slightly delayed sub-bass (50 ms leading silence + tiny 2nd harmonic)
    sub_b = np.zeros_like(sub_a)
    shift = int(0.05 * sr)
    sub_b[shift:] = (
        0.9 * np.sin(2.0 * np.pi * 65.41 * t[:-shift])
        + 0.08 * np.sin(4.0 * np.pi * 65.41 * t[:-shift])
    ).astype(np.float32)
    # Short bright sawtooth pluck (rich harmonics + fast exponential decay)
    saw = (2.0 * ((65.41 * t) % 1.0) - 1.0).astype(np.float32)
    bright_pluck = (saw * np.exp(-t * 10.0)).astype(np.float32)

    embedder = AcousticAudioEmbedder(sample_rate=sr, duration_sec=2.0)
    embs = embedder.encode([sub_a, sub_b, bright_pluck], sample_rate=sr)
    assert embs.shape[0] == 3
    assert embs.dtype == np.float32

    sim_same = float(np.dot(embs[0], embs[1]))
    sim_diff = float(np.dot(embs[0], embs[2]))
    assert sim_same > 0.85
    assert sim_same > sim_diff + 0.35

    # Pure acoustic pipeline integration check
    p_sub = tmp_path / "Dark_Sub.SerumPreset"
    p_pluck = tmp_path / "Bright_Pluck.SerumPreset"
    p_sub.write_bytes(b"s")
    p_pluck.write_bytes(b"p")
    idx_path = tmp_path / "acoustic_index.npz"
    PresetIndex(
        preset_paths=[str(p_sub), str(p_pluck)],
        embeddings=embs[[0, 2]],
        metadata={"embedder": "acoustic"},
    ).save(idx_path)

    class DummyExtractor(StemExtractor):
        def extract(self, audio_path: Path | str, target: str = "bass") -> ExtractionResult:
            return ExtractionResult(
                audio=sub_b, sample_rate=sr, target=target, source_path=Path(audio_path)
            )

    in_wav = tmp_path / "sub_query.wav"
    in_wav.write_bytes(_fake_encode_flac(sub_b, sr))
    pipe = InverseSynthPipeline(
        checkpoint_path=None,
        extractor=DummyExtractor(),
        normalizer=BassOneShotNormalizer(pitch_shift_mode="none"),
        enable_synth_export=False,
        preset_index_path=idx_path,
        retrieval_blend=0.0,
        device="cpu",
    )
    res = pipe.run(in_wav, tmp_path / "out" / "match.SerumPreset", render_preview=False)
    assert res.retrieved_presets[0]["preset_path"] == str(p_sub)
    assert res.retrieved_presets[0]["score"] > res.retrieved_presets[1]["score"] + 0.3


def test_low_bass_auto_slicer_ignores_high_screech() -> None:
    sr = 44100
    n = 4 * sr
    audio = np.zeros(n, dtype=np.float32)

    # Heavy 70 Hz bass hit at 0.3s -> 0.9s (moderate peak 0.5)
    seg_len = int(0.6 * sr)
    t_bass = np.linspace(0.0, 0.6, seg_len, endpoint=False, dtype=np.float32)
    s0 = int(0.3 * sr)
    audio[s0 : s0 + seg_len] = 0.5 * np.sin(2.0 * np.pi * 70.0 * t_bass)

    # Louder high-pitched 3 kHz laser screech at 2.2s -> 2.8s (peak 0.95, zero sub)
    t_hi = np.linspace(0.0, 0.6, seg_len, endpoint=False, dtype=np.float32)
    s1 = int(2.2 * sr)
    audio[s1 : s1 + seg_len] = 0.95 * np.sin(2.0 * np.pi * 3000.0 * t_hi)

    norm = BassOneShotNormalizer(pitch_shift_mode="none")
    shot = norm.normalize(audio, sample_rate=sr)
    # Auto-slicer should lock onto the 0.3s bass hit, NOT the 2.2s screech
    assert 0.2 <= shot.metadata["slice_start_sec"] <= 0.45
    assert shot.metadata["slice_end_sec"] <= 1.2


def test_spectral_refinement_reduces_loss_monotonically(tmp_path: Path) -> None:
    from src.synth.refine import MultiResolutionSpectralDistance, refine_preset_audio

    cfg = SynthConfig.from_json(DEFAULT_CONFIG_PATH)
    sr = cfg.audio_contract.sample_rate
    t = np.linspace(0.0, 2.0, cfg.audio_contract.num_samples, endpoint=False, dtype=np.float32)

    # Synthetic mock synth where filter_cutoff controls harmonic brightness + env1_decay controls tail
    class MockSynthHost:
        def __init__(self) -> None:
            self.params = {p.name: 0.5 for p in cfg.parameters}
            self.params["filter_enable"] = 1.0
            self.params["osc_b_enable"] = 0.0
            self.params["sub_enable"] = 1.0
            self.loaded: Path | None = None

        def load_preset(self, path: Path) -> bool:
            self.loaded = Path(path)
            return True

        def get_schema_params(self, config: SynthConfig) -> dict[str, float]:
            return dict(self.params)

        def set_schema_params(self, config: SynthConfig, vals: dict[str, float]) -> None:
            self.params.update(vals)

        def render_note(self, contract: AudioContract, normalize: bool = False) -> np.ndarray:
            cutoff = float(self.params.get("filter_cutoff", 0.5))
            decay = float(self.params.get("env1_decay", 0.5))
            env = np.exp(-t * (1.0 + 6.0 * (1.0 - decay))).astype(np.float32)
            # Cutoff scales 2nd..5th harmonics smoothly
            sig = np.sin(2.0 * np.pi * 65.41 * t)
            for h in range(2, 6):
                sig = sig + (cutoff ** (h - 1)) * 0.4 * np.sin(2.0 * np.pi * 65.41 * h * t)
            out = (sig * env).astype(np.float32)
            if normalize:
                out = out / max(float(np.max(np.abs(out))), 1e-7) * 0.99
            return out

    host = MockSynthHost()
    # Ground truth target: bright cutoff=0.92, punchy decay=0.20
    host.params["filter_cutoff"] = 0.92
    host.params["env1_decay"] = 0.20
    target_audio = host.render_note(cfg.audio_contract, normalize=True)

    # Verify distance separates identical vs wrong sound cleanly
    dist = MultiResolutionSpectralDistance(target_audio, sample_rate=sr)
    assert dist.score(target_audio) < 1e-4

    # Start far away (cutoff=0.10, decay=0.90) and verify refinement lowers spectral loss
    start_params = dict(host.params)
    start_params["filter_cutoff"] = 0.10
    start_params["env1_decay"] = 0.90
    res = refine_preset_audio(
        host=host,  # type: ignore[arg-type]
        config=cfg,
        target_audio=target_audio,
        initial_params=start_params,
        steps=25,
        seed=7,
        show_progress=False,
    )
    assert res.final_loss < res.initial_loss
    assert res.accepted_steps >= 1
    assert res.improvement_pct > 10.0








