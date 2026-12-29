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

    # SpecAugment: deterministic in eval(), active in train(), runs AFTER input_norm
    enc = AudioEncoder(latent_dim=32, spec_augment=True, conv_dropout=0.15)
    mel = torch.full((4, 1, 128, 80), -8.0, dtype=torch.float32)
    enc.train()
    _ = enc.forward_from_mel(mel)
    # Because input_norm runs BEFORE SpecAugment, running_mean tracks true -8.0 (not masked 0.0 spikes)
    assert float(enc.input_norm.running_mean.item()) < -0.5

    enc.eval()
    with torch.no_grad():
        e1 = enc.forward_from_mel(mel)
        e2 = enc.forward_from_mel(mel)
    assert torch.allclose(e1, e2)

    # active_when continuous threshold masking: osc_a_unison_detune ignored when osc_a_unison <= 0.05
    unison_idx = cont_names.index("osc_a_unison")
    detune_idx = cont_names.index("osc_a_unison_detune")
    warp_val_idx = cont_names.index("osc_a_warp_val")

    targ_u0 = targ_cont_a.clone()
    targ_u0[:, unison_idx] = 0.0
    targ_u0_err = targ_u0.clone()
    targ_u0_err[:, detune_idx] = 0.0  # pred is 0.5, but unison is 0.0 -> masked out!
    _, m_u0 = criterion(
        {"continuous": pred_cont, "categorical": pred_cat},
        {"continuous": targ_u0, "categorical": targ_cat},
    )
    _, m_u0_err = criterion(
        {"continuous": pred_cont, "categorical": pred_cat},
        {"continuous": targ_u0_err, "categorical": targ_cat},
    )
    assert m_u0_err["continuous_mse"] == pytest.approx(m_u0["continuous_mse"], abs=1e-7)

    # osc_a_warp_mode CE masked when osc_a_warp_val <= 0.05
    targ_w0 = targ_cont_a.clone()
    targ_w0[:, warp_val_idx] = 0.0
    pred_cat_wrong_warp = dict(pred_cat)
    wrong_logits = torch.zeros((2, 12))
    wrong_logits[:, 5] = 10.0  # confident wrong class (target is 0)
    pred_cat_wrong_warp["osc_a_warp_mode"] = wrong_logits
    _, m_w0_base = criterion(
        {"continuous": pred_cont, "categorical": pred_cat},
        {"continuous": targ_w0, "categorical": targ_cat},
    )
    _, m_w0_wrong = criterion(
        {"continuous": pred_cont, "categorical": pred_cat_wrong_warp},
        {"continuous": targ_w0, "categorical": targ_cat},
    )
    assert m_w0_wrong["categorical_ce"] == pytest.approx(m_w0_base["categorical_ce"], abs=1e-6)

    # When osc_a_warp_val > 0.05, wrong warp_mode logits MUST increase CE
    targ_w1 = targ_cont_a.clone()
    targ_w1[:, warp_val_idx] = 0.8
    _, m_w1_base = criterion(
        {"continuous": pred_cont, "categorical": pred_cat},
        {"continuous": targ_w1, "categorical": targ_cat},
    )
    _, m_w1_wrong = criterion(
        {"continuous": pred_cont, "categorical": pred_cat_wrong_warp},
        {"continuous": targ_w1, "categorical": targ_cat},
    )
    assert m_w1_wrong["categorical_ce"] > m_w1_base["categorical_ce"] + 0.1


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

    # 1. JUCE base64 roundtrip (vectorized across edge lengths and large payloads)
    rng_b64 = np.random.default_rng(2026)
    for n_bytes in (0, 1, 2, 3, 4, 5, 6, 17, 1024, 100_003):
        raw = rng_b64.bytes(n_bytes)
        enc = juce_b64_encode(raw)
        assert enc.startswith(f"{n_bytes}.")
        assert juce_b64_decode(enc) == raw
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


def _make_synthetic_serumpreset(
    name: str,
    osc_val: str = "osc_a",
    flt_val: str = "flt_a",
    fx_val: str = "fx_a",
    global_val: str = "glob_a",
) -> bytes:
    from src.synth.serum_preset import (
        _cbor_encode_text,
        build_xfer_json,
        rebuild_cbor_map,
    )

    cbor = rebuild_cbor_map(
        [
            _cbor_encode_text("FXRack0") + _cbor_encode_text(fx_val),
            _cbor_encode_text("Global0") + _cbor_encode_text(global_val),
            _cbor_encode_text("Oscillator0") + _cbor_encode_text(osc_val),
            _cbor_encode_text("VoiceFilter0") + _cbor_encode_text(flt_val),
            _cbor_encode_text("fileType") + _cbor_encode_text("SerumPreset"),
            _cbor_encode_text("presetName") + _cbor_encode_text(name),
        ]
    )
    return build_xfer_json(
        {
            "fileType": "SerumPreset",
            "presetName": name,
            "product": "Serum2",
            "version": 7.0,
        },
        cbor,
    )


def test_cbor_preset_crossover_and_module_groups() -> None:
    import hashlib

    from src.synth.serum_preset import (
        PRESET_MODULE_GROUPS,
        crossover_serumpresets,
        parse_xfer_json,
    )

    assert {"oscillators", "filters", "fx"}.issubset(PRESET_MODULE_GROUPS.keys())
    preset_a = _make_synthetic_serumpreset("ParentA", "osc_A", "flt_A", "fx_A", "glob_A")
    preset_b = _make_synthetic_serumpreset("ParentB", "osc_B", "flt_B", "fx_B", "glob_B")

    hyb_fx = crossover_serumpresets(
        preset_a, preset_b, ["fx"], preset_name="Hyb_FX", description="A x B fx"
    )
    hdr, _rest, zstd_frame, cbor = parse_xfer_json(hyb_fx)
    assert hdr["presetName"] == "Hyb_FX"
    assert hdr["hash"] == hashlib.md5(zstd_frame).hexdigest()
    assert b"osc_A" in cbor and b"flt_A" in cbor and b"glob_A" in cbor
    assert b"fx_B" in cbor and b"fx_A" not in cbor

    hyb_osc_flt = crossover_serumpresets(
        preset_a, preset_b, ["oscillators", "filters"], preset_name="Hyb_OF"
    )
    _, _, _, cbor2 = parse_xfer_json(hyb_osc_flt)
    assert b"osc_B" in cbor2 and b"flt_B" in cbor2
    assert b"fx_A" in cbor2 and b"glob_A" in cbor2

    with pytest.raises(ValueError, match="Unknown preset module group"):
        crossover_serumpresets(preset_a, preset_b, ["nonexistent_group"])


def test_multidir_discovery_manifest_and_bass_quality_filter(tmp_path: Path) -> None:
    from src.synth.host import evaluate_bass_audio_quality, load_preset_manifest

    cfg = SynthConfig.from_json(DEFAULT_CONFIG_PATH)
    dir_a = tmp_path / "pack_a"
    dir_b = tmp_path / "pack_b"
    (dir_a / "Sustains").mkdir(parents=True)
    (dir_b / "Factory").mkdir(parents=True)

    p1 = dir_a / "Sustains" / "BS - Sustain Growl.SerumPreset"
    p2 = dir_a / "Sustains" / "Legacy.fxp"
    p3 = dir_b / "Factory" / "Wobble_Sub.SerumPreset"
    p4 = dir_b / "Factory" / "SFX_Riser.SerumPreset"
    for p in (p1, p2, p3, p4):
        p.write_bytes(b"dummy")

    found = discover_presets(
        [dir_a, dir_b],
        keywords=cfg.preset_filter_keywords,
        exclude_keywords=cfg.preset_exclude_keywords,
        extensions=[".serumpreset"],
    )
    assert found == sorted([p1, p3], key=lambda p: str(p).lower())

    manifest = tmp_path / "catalog.json"
    manifest.write_text(
        json.dumps({"all_presets": [str(p1), str(p3), str(tmp_path / "missing.SerumPreset")]}),
        encoding="utf-8",
    )
    loaded = load_preset_manifest(manifest)
    assert loaded == [p1, p3]

    sr = 44100
    t = np.linspace(0.0, 2.0, 2 * sr, endpoint=False, dtype=np.float32)
    good_bass = (0.5 * np.sin(2.0 * np.pi * 65.41 * t) + 0.2 * np.sin(2.0 * np.pi * 196.23 * t)).astype(
        np.float32
    )
    high_chime = (0.5 * np.sin(2.0 * np.pi * 4000.0 * t)).astype(np.float32)
    tiny_click = np.zeros(2 * sr, dtype=np.float32)
    tiny_click[: int(0.02 * sr)] = 0.8

    ok_bass, m_bass = evaluate_bass_audio_quality(good_bass, sample_rate=sr)
    ok_chime, m_chime = evaluate_bass_audio_quality(high_chime, sample_rate=sr)
    ok_click, _ = evaluate_bass_audio_quality(tiny_click, sample_rate=sr)
    assert ok_bass and m_bass["low_energy_ratio"] > 0.9
    assert not ok_chime and m_chime["low_energy_ratio"] < 0.05
    assert not ok_click


def test_expand_preset_library_screening_hybridization_dedup_and_index(tmp_path: Path) -> None:
    from src.synth.expand_presets import expand_preset_library
    from src.synth.preset_index import build_preset_index
    from src.synth.serum_preset import parse_xfer_json

    cfg = SynthConfig.from_json(DEFAULT_CONFIG_PATH)
    sr = cfg.audio_contract.sample_rate
    t = np.linspace(0.0, 2.0, cfg.audio_contract.num_samples, endpoint=False, dtype=np.float32)

    presets_dir = tmp_path / "presets"
    (presets_dir / "Bass").mkdir(parents=True)
    (presets_dir / "Factory").mkdir(parents=True)
    (presets_dir / "SFX").mkdir(parents=True)

    p_bass1 = presets_dir / "Bass" / "BS - Deep Sub.SerumPreset"
    p_bass2 = presets_dir / "Bass" / "Reese Growl.SerumPreset"
    p_synth_good = presets_dir / "Factory" / "Fat Synth.SerumPreset"
    p_synth_high = presets_dir / "Factory" / "Glass Chime.SerumPreset"
    p_synth_organ = presets_dir / "Factory" / "OR - Leslie Organ.SerumPreset"
    p_sfx = presets_dir / "SFX" / "Laser Riser.SerumPreset"

    p_bass1.write_bytes(_make_synthetic_serumpreset("Deep Sub", "osc_sub", "flt_dark", "fx_clean"))
    p_bass2.write_bytes(_make_synthetic_serumpreset("Reese Growl", "osc_reese", "flt_mid", "fx_dist"))
    p_synth_good.write_bytes(_make_synthetic_serumpreset("Fat Synth", "osc_saw", "flt_bright", "fx_comp"))
    p_synth_high.write_bytes(_make_synthetic_serumpreset("Glass Chime", "osc_chime", "flt_high", "fx_verb"))
    p_synth_organ.write_bytes(_make_synthetic_serumpreset("Leslie Organ", "osc_sub", "flt_dark", "fx_clean"))
    p_sfx.write_bytes(_make_synthetic_serumpreset("Laser Riser", "osc_sub", "flt_dark", "fx_clean"))

    class MockExpansionHost:
        def __init__(self) -> None:
            self.backend = "pedalboard"
            self.current_bytes: bytes = b""
            self.params: dict[str, float] = {p.name: 0.5 for p in cfg.parameters}
            self.params["filter_enable"] = 1.0
            self.params["sub_enable"] = 1.0
            self.params["osc_b_enable"] = 0.0
            self.params["env1_attack"] = 0.02

        def load_preset_bytes(self, data: bytes) -> bool:
            self.current_bytes = bytes(data)
            self.params = {p.name: 0.5 for p in cfg.parameters}
            self.params["filter_enable"] = 1.0
            self.params["sub_enable"] = 1.0
            self.params["osc_b_enable"] = 0.0
            self.params["env1_attack"] = 0.02
            return True

        def load_preset(self, path: Path) -> bool:
            return self.load_preset_bytes(Path(path).read_bytes())

        def get_schema_params(self, config: SynthConfig) -> dict[str, float]:
            return dict(self.params)

        def set_schema_params(self, config: SynthConfig, vals: dict[str, float]) -> None:
            self.params.update(vals)

        def export_current_serumpreset_bytes(
            self,
            preset_name: str = "Hybrid",
            author: str = "Test",
            description: str = "",
            sample_rate: int | None = None,
        ) -> bytes:
            return self.current_bytes

        def render_note(self, contract: AudioContract, normalize: bool = False) -> np.ndarray:
            _, _, _, cbor = parse_xfer_json(self.current_bytes)
            if b"osc_chime" in cbor:
                return (0.4 * np.sin(2.0 * np.pi * 4200.0 * t)).astype(np.float32)

            # Distinct harmonic & envelope signatures per module combination + knob state
            cutoff = float(self.params.get("filter_cutoff", 0.5))
            decay = float(self.params.get("env1_decay", 0.5))
            warp = float(self.params.get("osc_a_warp_val", 0.5))
            sig = 0.45 * np.sin(2.0 * np.pi * 65.41 * t)
            if b"osc_reese" in cbor:
                sig = sig + 0.35 * np.sin(2.0 * np.pi * 131.5 * t)
            elif b"osc_saw" in cbor:
                sig = sig + 0.30 * np.sin(2.0 * np.pi * 196.23 * t) + 0.25 * np.sin(2.0 * np.pi * 327.0 * t)
            if b"flt_mid" in cbor:
                sig = sig + (0.2 + 0.5 * cutoff) * np.sin(2.0 * np.pi * 650.0 * t)
            elif b"flt_bright" in cbor:
                sig = sig + (0.3 + 0.6 * cutoff) * np.sin(2.0 * np.pi * 1400.0 * t)
            if b"fx_dist" in cbor:
                sig = np.tanh(sig * (2.5 + 3.0 * warp))
            elif b"fx_comp" in cbor:
                sig = sig + 0.25 * np.sin(2.0 * np.pi * 2400.0 * t) * cutoff
            env = np.exp(-t * (0.4 + 4.0 * (1.0 - decay))).astype(np.float32)
            return (sig * env).astype(np.float32)

    mock_host = MockExpansionHost()
    out_dir = tmp_path / "expanded"
    idx_out = tmp_path / "direct_acoustic.npz"

    res = expand_preset_library(
        config=cfg,
        presets_dir=presets_dir,
        output_dir=out_dir,
        target_hybrids=4,
        include_bass_capable_synths=True,
        dedup_threshold=0.995,
        workers=1,
        seed=123,
        save_acoustic_index=idx_out,
        host=mock_host,  # type: ignore[arg-type]
    )

    assert len(res.real_bass_presets) == 2
    assert len(res.bass_capable_synth_presets) == 1
    assert res.bass_capable_synth_presets[0].name == "Fat Synth.SerumPreset"
    assert len(res.hybrid_presets) >= 2
    assert res.catalog_path.exists()
    assert idx_out.exists()

    # Verify saved catalog schema & direct acoustic PresetIndex alignment
    catalog = json.loads(res.catalog_path.read_text(encoding="utf-8"))
    assert len(catalog["all_presets"]) == len(res.all_presets)
    for hyb in res.hybrid_presets:
        assert hyb.exists()
        assert str(hyb.resolve()) in catalog["hybrid_metadata"]
        meta = catalog["hybrid_metadata"][str(hyb.resolve())]
        assert meta["recipe"] in {"fx_swap", "filter_swap", "osc_swap", "dual_swap", "macro_knob_variant"}
        assert meta["base_parent"]

    direct_idx = PresetIndex.load(idx_out)
    assert len(direct_idx) == len(res.all_presets)
    assert direct_idx.metadata["embedder"] == "acoustic"

    # Also verify preset_index.py indexes from --preset-manifest cleanly
    rebuilt_idx = build_preset_index(
        output_path=tmp_path / "rebuilt_acoustic.npz",
        config=cfg,
        embedder="acoustic",
        preset_manifest=res.catalog_path,
        host=mock_host,  # type: ignore[arg-type]
        workers=1,
    )
    assert len(rebuilt_idx) == len(res.all_presets)
    assert rebuilt_idx.metadata["preset_manifest"] == str(res.catalog_path)


def test_dataset_gen_disjoint_split_clean_seeds_and_pitch_aug(tmp_path: Path) -> None:
    import tarfile

    cfg = SynthConfig.from_json(DEFAULT_CONFIG_PATH)
    presets_dir = tmp_path / "presets"
    presets_dir.mkdir()

    reals = [presets_dir / f"Real_Bass_{i}.SerumPreset" for i in range(4)]
    hybs = [presets_dir / f"HYB_W00_0000{i}_FX.SerumPreset" for i in range(2)]
    for p in reals + hybs:
        p.write_bytes(b"preset")

    catalog_path = tmp_path / "catalog.json"
    catalog = {
        "all_presets": [str(p.resolve()) for p in reals + hybs],
        "hybrid_metadata": {
            str(hybs[0].resolve()): {"recipe": "fx_swap", "base_parent": str(reals[0].resolve())},
            str(hybs[1].resolve()): {"recipe": "filter_swap", "base_parent": str(reals[1].resolve())},
        },
    }
    catalog_path.write_text(json.dumps(catalog), encoding="utf-8")

    class PitchAwareHost:
        def __init__(self) -> None:
            self.backend = "pedalboard"
            self.cur_name = "init"

        def load_preset(self, path: Path) -> bool:
            self.cur_name = Path(path).name
            return True

        def get_schema_params(self, config: SynthConfig) -> dict[str, float]:
            return {p.name: 0.4 for p in config.parameters}

        def set_schema_params(self, config: SynthConfig, vals: dict[str, float]) -> None:
            pass

        def render_note(
            self,
            contract: AudioContract,
            midi_note: int | None = None,
            normalize: bool = False,
        ) -> np.ndarray:
            note = contract.target_midi_note if midi_note is None else int(midi_note)
            t = np.linspace(0.0, contract.duration_sec, contract.num_samples, endpoint=False, dtype=np.float32)
            return (0.4 * np.sin(2.0 * np.pi * midi_to_hz(note) * t)).astype(np.float32)

    shards_dir = tmp_path / "shards"
    with (
        patch("src.synth.dataset_gen.encode_flac_bytes", side_effect=_fake_encode_flac),
        patch("src.synth.dataset_gen.decode_flac_bytes", side_effect=_fake_decode_flac),
    ):
        stats = generate_sharded_dataset(
            host=PitchAwareHost(),  # type: ignore[arg-type]
            config=cfg,
            output_dir=shards_dir,
            preset_manifest=catalog_path,
            num_samples=24,
            samples_per_shard=12,
            mutations_per_preset=4,
            domain_rand_prob=0.5,
            val_preset_fraction=0.35,
            include_clean_seeds=True,
            pitch_aug_prob=0.75,
            midi_min=28,
            midi_max=43,
            seed=7,
        )

        assert stats.total_samples == 24
        manifest = json.loads(stats.manifest_path.read_text(encoding="utf-8"))
        assert manifest["preset_disjoint_split"] is True
        assert manifest["train_shards"] and manifest["val_shards"]
        assert manifest["include_clean_seeds"] is True
        assert manifest["pitch_aug_prob"] == pytest.approx(0.75)

        def _read_metas(shard_names: list[str]) -> list[dict]:
            out = []
            for sname in shard_names:
                with tarfile.open(shards_dir / sname, "r") as tf:
                    for m in tf.getmembers():
                        if m.name.endswith(".json"):
                            fh = tf.extractfile(m)
                            assert fh is not None
                            out.append(json.loads(fh.read().decode("utf-8")))
            return out

        train_metas = _read_metas(manifest["train_shards"])
        val_metas = _read_metas(manifest["val_shards"])
        train_presets_seen = {m["seed_preset"] for m in train_metas}
        val_presets_seen = {m["seed_preset"] for m in val_metas}
        assert not (train_presets_seen & val_presets_seen)

        # Clean seed anchors must be dry + C2; mutated samples must include augmented MIDI notes
        all_metas = train_metas + val_metas
        clean_metas = [m for m in all_metas if m["is_clean_seed"]]
        mut_metas = [m for m in all_metas if not m["is_clean_seed"]]
        assert len(clean_metas) >= 2
        assert all(m["midi_note"] == 36 and not m["domain_randomization"]["applied"] for m in clean_metas)
        assert any(m["midi_note"] != 36 for m in mut_metas)
        assert all(28 <= m["midi_note"] <= 43 for m in all_metas)

        # split_shards honors manifest.json AND train_*/val_* fallback without manifest.json
        t_shards, v_shards = split_shards(shards_dir, val_fraction=0.15, seed=42)
        assert [p.name for p in t_shards] == manifest["train_shards"]
        assert [p.name for p in v_shards] == manifest["val_shards"]

        stats.manifest_path.unlink()
        t_shards2, v_shards2 = split_shards(shards_dir, val_fraction=0.15, seed=42)
        assert [p.name for p in t_shards2] == manifest["train_shards"]
        assert [p.name for p in v_shards2] == manifest["val_shards"]


def test_train_warmup_custom_channels_resume_and_history(tmp_path: Path) -> None:
    from src.pipeline import load_inverse_synth_checkpoint

    cfg = SynthConfig.from_json(DEFAULT_CONFIG_PATH)
    shards_dir = tmp_path / "shards"
    ckpt_dir = tmp_path / "ckpt_custom"
    rng = np.random.default_rng(55)

    with (
        patch("src.synth.dataset_gen.encode_flac_bytes", side_effect=_fake_encode_flac),
        patch("src.synth.dataset_gen.decode_flac_bytes", side_effect=_fake_decode_flac),
    ):
        base_params = {p.name: 0.5 for p in cfg.parameters}
        with TarShardWriter(shards_dir, samples_per_shard=2, prefix="train_w00") as w_tr:
            for i in range(4):
                vst_vals, cont, cat = mutate_parameters(base_params, cfg, rng)
                audio = (0.3 * rng.standard_normal(cfg.audio_contract.num_samples)).astype(np.float32)
                w_tr.write_sample(
                    f"tr_{i:04d}",
                    audio,
                    cfg.audio_contract.sample_rate,
                    {"sample_id": f"tr_{i:04d}", "continuous": cont, "categorical": cat, "params": vst_vals},
                )
        with TarShardWriter(shards_dir, samples_per_shard=2, prefix="val_w00") as w_va:
            for i in range(2):
                vst_vals, cont, cat = mutate_parameters(base_params, cfg, rng)
                audio = (0.3 * rng.standard_normal(cfg.audio_contract.num_samples)).astype(np.float32)
                w_va.write_sample(
                    f"va_{i:04d}",
                    audio,
                    cfg.audio_contract.sample_rate,
                    {"sample_id": f"va_{i:04d}", "continuous": cont, "categorical": cat, "params": vst_vals},
                )

        res = train(
            shards_dir=shards_dir,
            config_path=DEFAULT_CONFIG_PATH,
            checkpoint_dir=ckpt_dir,
            epochs=3,
            batch_size=2,
            lr=1e-3,
            val_fraction=0.15,
            num_workers=0,
            latent_dim=64,
            channels=(16, 32, 64, 128),
            warmup_epochs=1,
            device="cpu",
            cache_mels=True,
        )
        assert res["best_checkpoint"].exists()
        assert res["history_path"].exists()
        hist = json.loads(res["history_path"].read_text(encoding="utf-8"))
        assert hist["model_kwargs"]["channels"] == [16, 32, 64, 128]
        assert len(hist["history"]) == 3
        assert hist["split_mode"].startswith("preset-disjoint")

        # Reload custom-channel checkpoint through pipeline helper
        loaded_model, loaded_cfg = load_inverse_synth_checkpoint(res["best_checkpoint"], device="cpu")
        assert loaded_cfg.instrument == "bass"
        dummy_wav = torch.zeros((1, cfg.audio_contract.num_samples), dtype=torch.float32)
        pred = loaded_model.predict_params(dummy_wav)
        assert len(pred) == len(cfg.parameters)

        # Resume training from saved checkpoint
        res2 = train(
            shards_dir=shards_dir,
            config_path=DEFAULT_CONFIG_PATH,
            checkpoint_dir=tmp_path / "ckpt_resumed",
            epochs=1,
            batch_size=2,
            lr=5e-4,
            val_fraction=0.15,
            num_workers=0,
            latent_dim=64,
            channels=(16, 32, 64, 128),
            warmup_epochs=3,  # must clamp safely for 1-epoch run
            resume_from=res["best_checkpoint"],
            device="cpu",
            cache_mels=True,
        )
        assert res2["best_checkpoint"].exists()


def test_sub_invariant_growl_modulation_and_tail_scoring() -> None:
    """Verify AcousticAudioEmbedder v2 & MultiResolutionSpectralDistance separate growl timbres & stutters."""
    from src.model.acoustic_encoder import AcousticAudioEmbedder
    from src.synth.refine import MultiResolutionSpectralDistance

    sr = 44100
    t = np.linspace(0.0, 2.0, 2 * sr, endpoint=False, dtype=np.float32)

    # All three share an identical dominant 90%+ 52 Hz sub-bass, differing ONLY in >250 Hz growl!
    sub_base = 0.85 * np.sin(2.0 * np.pi * 52.0 * t)
    gate_short = np.where(t < 0.60, 1.0, np.exp(-(t - 0.60) * 35.0)).astype(np.float32)
    gate_long = np.where(t < 1.45, 1.0, np.exp(-(t - 1.45) * 35.0)).astype(np.float32)

    # 1. Target: 0.60s smooth single vowel growl centered near 900 Hz
    smooth_growl = ((sub_base + 0.18 * np.sin(2.0 * np.pi * 900.0 * t)) * gate_short).astype(
        np.float32
    )
    # 2. Close match: 0.60s smooth vowel growl near 930 Hz
    similar_growl = ((sub_base + 0.18 * np.sin(2.0 * np.pi * 930.0 * t)) * gate_short).astype(
        np.float32
    )
    # 3. Wrong rhythm: same 52 Hz sub + 12 Hz machine-gun stuttering growl
    stutter_env = (0.5 + 0.5 * np.sign(np.sin(2.0 * np.pi * 12.0 * t))).astype(np.float32)
    stutter_growl = (
        (sub_base + 0.22 * stutter_env * np.sin(2.0 * np.pi * 900.0 * t)) * gate_short
    ).astype(np.float32)
    # 4. Wrong timbre + sustained tail: 1.45s bright 3.5 kHz screech
    long_screech = ((sub_base + 0.20 * np.sin(2.0 * np.pi * 3500.0 * t)) * gate_long).astype(
        np.float32
    )

    emb = AcousticAudioEmbedder(sample_rate=sr, duration_sec=2.0)
    vecs = emb.encode([smooth_growl, similar_growl, stutter_growl, long_screech], sample_rate=sr)
    sim_similar = float(np.dot(vecs[0], vecs[1]))
    sim_stutter = float(np.dot(vecs[0], vecs[2]))
    sim_screech = float(np.dot(vecs[0], vecs[3]))
    assert sim_similar > sim_stutter + 0.08
    assert sim_similar > sim_screech + 0.15

    # Refiner distance must strongly prefer similar_growl over stutter_growl and long_screech
    dist = MultiResolutionSpectralDistance(smooth_growl, sample_rate=sr)
    assert dist.score_end_samples > dist.active_end_samples
    d_sim = dist.score(similar_growl)
    d_stut = dist.score(stutter_growl)
    d_long = dist.score(long_screech)
    assert d_sim < d_stut
    assert d_sim < d_long

    # Sub-ratio invariance & mild reverb tolerance:
    # A real metallic growl with +7 dB hotter mids + gentle decaying reverb tail must beat
    # a muddy sub-heavy flat drone that cuts off dead dry at 0.60s.
    gate_reverb = np.where(t < 0.60, 1.0, 0.32 * np.exp(-(t - 0.60) * 6.0)).astype(np.float32)
    hot_growl_reverb = (
        (sub_base + 0.42 * np.sin(2.0 * np.pi * 920.0 * t)) * gate_reverb
    ).astype(np.float32)
    rng = np.random.default_rng(7)
    muddy_flat_buzz = (
        (sub_base + 0.16 * rng.standard_normal(t.shape[0]).astype(np.float32)) * gate_short
    ).astype(np.float32)
    d_hot_growl = dist.score(hot_growl_reverb)
    d_muddy_buzz = dist.score(muddy_flat_buzz)
    assert d_hot_growl < d_muddy_buzz


def test_refinement_top3_finalist_tournament(tmp_path: Path) -> None:
    """Verify Phase 1b mini-polish lets a better-structured finalist overtake an initially closer preset."""
    from src.synth.refine import refine_preset_audio

    cfg = SynthConfig.from_json(DEFAULT_CONFIG_PATH)
    sr = cfg.audio_contract.sample_rate
    t = np.linspace(0.0, 2.0, cfg.audio_contract.num_samples, endpoint=False, dtype=np.float32)
    gate = np.where(t < 0.60, 1.0, np.exp(-(t - 0.60) * 30.0)).astype(np.float32)

    p_good = tmp_path / "good_growl.SerumPreset"
    p_mediocre = tmp_path / "mediocre_buzz.SerumPreset"
    p_bad = tmp_path / "bad_screech.SerumPreset"
    for p in (p_good, p_mediocre, p_bad):
        p.write_bytes(b"mock")

    # Target: sub + 900 Hz formant (achievable by p_good when filter_cutoff ~= 0.85)
    target_audio = (
        (0.8 * np.sin(2.0 * np.pi * 55.0 * t) + 0.35 * np.sin(2.0 * np.pi * 900.0 * t)) * gate
    ).astype(np.float32)

    class TournamentMockHost:
        def __init__(self) -> None:
            self.preset: str = ""
            self.params: dict[str, float] = {p.name: 0.5 for p in cfg.parameters}
            self.params["filter_enable"] = 1.0
            self.params["osc_b_enable"] = 0.0
            self.params["sub_enable"] = 1.0

        def load_preset(self, path: Path) -> bool:
            self.preset = Path(path).name
            self.params = {p.name: 0.5 for p in cfg.parameters}
            self.params["filter_enable"] = 1.0
            self.params["osc_b_enable"] = 0.0
            self.params["sub_enable"] = 1.0
            # p_good starts with cutoff slightly off (0.35), while p_mediocre is fixed-formant near 1400 Hz
            if self.preset == "good_growl.SerumPreset":
                self.params["filter_cutoff"] = 0.35
            return True

        def get_schema_params(self, config: SynthConfig) -> dict[str, float]:
            return dict(self.params)

        def set_schema_params(self, config: SynthConfig, vals: dict[str, float]) -> None:
            self.params.update(vals)

        def render_note(
            self,
            contract: AudioContract,
            midi_note: int | None = None,
            note_duration_sec: float | None = None,
            normalize: bool = False,
        ) -> np.ndarray:
            cutoff = float(self.params.get("filter_cutoff", 0.5))
            if self.preset == "good_growl.SerumPreset":
                # Smoothly sweeps formant frequency from 300 Hz -> 1100 Hz via filter_cutoff
                freq = 300.0 + 700.0 * cutoff
                sig = 0.8 * np.sin(2.0 * np.pi * 55.0 * t) + 0.35 * np.sin(2.0 * np.pi * freq * t)
            elif self.preset == "mediocre_buzz.SerumPreset":
                # Stuck at wrong formant 1450 Hz regardless of cutoff
                sig = 0.8 * np.sin(2.0 * np.pi * 55.0 * t) + 0.35 * np.sin(2.0 * np.pi * 1450.0 * t)
            else:
                # Wrong 4200 Hz screech
                sig = 0.8 * np.sin(2.0 * np.pi * 55.0 * t) + 0.45 * np.sin(2.0 * np.pi * 4200.0 * t)
            out = (sig * gate).astype(np.float32)
            if normalize:
                out = out / max(float(np.max(np.abs(out))), 1e-7) * 0.99
            return out

    host = TournamentMockHost()
    res = refine_preset_audio(
        host=host,  # type: ignore[arg-type]
        config=cfg,
        target_audio=target_audio,
        candidate_presets=[p_mediocre, p_good, p_bad],
        steps=40,
        seed=12,
        show_progress=False,
    )
    assert res.best_preset_path == p_good
    assert res.final_loss < res.initial_loss
    assert res.steps_run == 40
    assert len(res.phase1_rankings) == 3
    assert len(res.runner_up_audios) == 2
    assert all(p != p_good for p, _loss, _aud in res.runner_up_audios)


def test_multipitch_preset_index_dedup_and_real_quota(tmp_path: Path) -> None:
    """Verify multi-pitch indexing loads once per preset, deduplicates queries, and enforces real-preset quota."""
    from src.synth.preset_index import PresetIndex, build_preset_index

    cfg = SynthConfig.from_json(DEFAULT_CONFIG_PATH)
    sr = cfg.audio_contract.sample_rate
    t = np.linspace(0.0, 2.0, cfg.audio_contract.num_samples, endpoint=False, dtype=np.float32)

    presets_dir = tmp_path / "presets"
    presets_dir.mkdir()
    p_real_a = presets_dir / "BS - Real Growl A.SerumPreset"
    p_real_b = presets_dir / "BS - Real Growl B.SerumPreset"
    p_hyb_1 = presets_dir / "HYB_W00_00001_VAR.SerumPreset"
    p_hyb_2 = presets_dir / "HYB_W00_00002_FLT.SerumPreset"
    p_hyb_3 = presets_dir / "HYB_W00_00003_OSC.SerumPreset"
    for p in (p_real_a, p_real_b, p_hyb_1, p_hyb_2, p_hyb_3):
        p.write_bytes(b"mock")

    class MultiPitchMockHost:
        def __init__(self) -> None:
            self.load_calls = 0
            self.current: str = ""

        def load_preset(self, path: Path) -> bool:
            self.load_calls += 1
            self.current = Path(path).name
            return True

        def render_note(
            self,
            contract: AudioContract,
            midi_note: int | None = None,
            normalize: bool = False,
        ) -> np.ndarray:
            note = midi_note if midi_note is not None else contract.target_midi_note
            f0 = 440.0 * (2.0 ** ((note - 69) / 12.0))
            # Give each preset a distinct harmonic formant frequency
            formant_map = {
                "BS - Real Growl A.SerumPreset": 900.0,
                "BS - Real Growl B.SerumPreset": 1300.0,
                "HYB_W00_00001_VAR.SerumPreset": 920.0,
                "HYB_W00_00002_FLT.SerumPreset": 950.0,
                "HYB_W00_00003_OSC.SerumPreset": 980.0,
            }
            ff = formant_map[self.current]
            sig = (0.7 * np.sin(2.0 * np.pi * f0 * t) + 0.3 * np.sin(2.0 * np.pi * ff * t)).astype(
                np.float32
            )
            return sig

    host = MultiPitchMockHost()
    out_npz = tmp_path / "multi_pitch.npz"
    idx = build_preset_index(
        output_path=out_npz,
        presets_dir=presets_dir,
        config=cfg,
        use_keyword_filter=False,
        embedder="acoustic",
        host=host,  # type: ignore[arg-type]
        midi_notes=[28, 32, 36],
    )
    # 5 presets loaded ONCE each, rendered at 3 MIDI notes -> 15 rows
    assert host.load_calls == 5
    assert len(idx) == 15
    assert idx.metadata["midi_notes"] == [28, 32, 36]
    assert idx.metadata["num_unique_presets"] == 5

    # Round-trip save/load preserves midi_notes
    loaded = PresetIndex.load(out_npz)
    assert loaded.midi_notes is not None
    assert loaded.midi_notes.shape == (15,)

    # Query with a synthetic E1 (MIDI 28) + 920 Hz clip -> deduplicates to unique presets
    from src.model.acoustic_encoder import AcousticAudioEmbedder

    emb = AcousticAudioEmbedder(sample_rate=sr, duration_sec=2.0)
    f_e1 = 440.0 * (2.0 ** ((28 - 69) / 12.0))
    query_wav = (
        0.7 * np.sin(2.0 * np.pi * f_e1 * t) + 0.3 * np.sin(2.0 * np.pi * 920.0 * t)
    ).astype(np.float32)
    q_vec = emb.encode([query_wav], sample_rate=sr)[0]

    matches_all = loaded.query(q_vec, top_k=4, real_min_fraction=0.0)
    assert len(matches_all) == 4
    assert len({m.preset_path for m in matches_all}) == 4  # strictly deduplicated across pitches
    assert matches_all[0].midi_note == 28  # matched E1 register without resampling!

    # Enforce real_min_fraction=0.5 -> at least 2 of 4 matches must be real (non-HYB) presets
    matches_bal = loaded.query(q_vec, top_k=4, real_min_fraction=0.5)
    assert len(matches_bal) == 4
    assert sum(not m.is_hybrid for m in matches_bal) >= 2

    # Enforce real_min_fraction=1.0 -> ONLY real presets returned
    matches_real = loaded.query(q_vec, top_k=4, real_min_fraction=1.0)
    assert len(matches_real) == 2
    assert all(not m.is_hybrid for m in matches_real)


def test_benchmark_retrieval_pipeline_and_demucs_sim(tmp_path: Path) -> None:
    """Verify benchmark_retrieval Demucs simulator, GrowlMFCCEmbedder, and cache evaluation."""
    from src.synth.benchmark_retrieval import (
        classify_preset_family,
        run_benchmark,
        simulate_demucs_bass_full,
    )

    assert classify_preset_family(Path("Presets/Avant/DUBSTEP/BS - Formant Growl.SerumPreset")) == "dubstep_growl"
    assert classify_preset_family(Path("Presets/Factory/Hoover/HV - Whomever.SerumPreset")) == "distractor_nonbass"
    assert classify_preset_family(Path("Presets/Factory/Bass/Reese/BA - Reese.SerumPreset")) == "reese"

    sr = 44100
    t = np.linspace(0.0, 2.0, 2 * sr, endpoint=False, dtype=np.float32)
    f_g1 = 51.91
    f_c2 = 65.41

    # Build a synthetic 6-preset cached bank across 3 families (2 per family)
    specs = [
        ("BS - Growl 1.SerumPreset", "dubstep_growl", 900.0, 0.35),
        ("BS - Growl 2.SerumPreset", "dubstep_growl", 960.0, 0.35),
        ("BA - Reese 1.SerumPreset", "reese", 420.0, 0.25),
        ("BA - Reese 2.SerumPreset", "reese", 450.0, 0.25),
        ("HV - Whomever.SerumPreset", "distractor_nonbass", 3200.0, 0.55),
        ("LD - Lead.SerumPreset", "distractor_nonbass", 3500.0, 0.55),
    ]
    m0_list, m1_list, paths, fams = [], [], [], []
    for name, fam, ff, amp in specs:
        w0 = (0.7 * np.sin(2.0 * np.pi * f_g1 * t) + amp * np.sin(2.0 * np.pi * ff * t)).astype(np.float32)
        w1 = (0.7 * np.sin(2.0 * np.pi * f_c2 * t) + amp * np.sin(2.0 * np.pi * ff * t)).astype(np.float32)
        w0 = w0 / max(float(np.max(np.abs(w0))), 1e-7) * 0.99
        w1 = w1 / max(float(np.max(np.abs(w1))), 1e-7) * 0.99
        m0_list.append(np.clip(np.round(w0 * 32767.0), -32768, 32767).astype(np.int16))
        m1_list.append(np.clip(np.round(w1 * 32767.0), -32768, 32767).astype(np.int16))
        paths.append(str(tmp_path / name))
        fams.append(fam)

    # Create Demucs-degraded queries for the first 2 growl presets
    dmc0 = simulate_demucs_bass_full(m0_list[0].astype(np.float32) / 32767.0, sr=sr, seed=1)
    dmc1 = simulate_demucs_bass_full(m0_list[2].astype(np.float32) / 32767.0, sr=sr, seed=2)
    assert dmc0.shape == (2 * sr,)
    assert np.all(np.isfinite(dmc0))

    cache_path = tmp_path / "bank.npz"
    meta = {
        "sample_rate": sr,
        "midi_notes": [32, 36],
        "preset_paths": paths,
        "families": fams,
    }
    np.savez_compressed(
        cache_path,
        bank_m0_pcm=np.stack(m0_list, axis=0),
        bank_m1_pcm=np.stack(m1_list, axis=0),
        mut_indices=np.array([0, 2], dtype=np.int32),
        mut_pcm=np.stack([m0_list[0], m0_list[2]], axis=0),
        dmc_indices=np.array([0, 2], dtype=np.int32),
        dmc_pcm=np.stack(
            [
                np.clip(np.round(dmc0 * 32767.0), -32768, 32767).astype(np.int16),
                np.clip(np.round(dmc1 * 32767.0), -32768, 32767).astype(np.int16),
            ],
            axis=0,
        ),
        meta_json=np.array(json.dumps(meta), dtype=np.str_),
    )

    compare_dir = tmp_path / "compare"
    cards = run_benchmark(
        cache_path=cache_path,
        encoders_list=["acoustic_v2", "growl_mfcc"],
        compare_dir=compare_dir,
    )
    assert len(cards) == 2
    assert (compare_dir / "results.json").exists()
    for card in cards:
        assert card.family_top1 == pytest.approx(100.0)
        assert card.mutated_top1 == pytest.approx(100.0)


def test_ast_embedder_index_real_only_and_pipeline(tmp_path: Path) -> None:
    """Verify ASTAudioEmbedder, real-only AST indexing, and pure-AST pipeline integration."""
    from types import SimpleNamespace
    from src.model.ast_encoder import ASTAudioEmbedder
    from src.synth.preset_index import PresetIndex, build_preset_index

    class FakeASTFeatureExtractor:
        sampling_rate = 16000

        def __call__(self, audios, sampling_rate, return_tensors):
            assert sampling_rate == 16000
            max_len = max(len(a) for a in audios)
            mat = np.zeros((len(audios), max_len), dtype=np.float32)
            for i, a in enumerate(audios):
                mat[i, : len(a)] = a
            return {"input_values": torch.from_numpy(mat)}

    class FakeASTModel:
        def eval(self):
            return self

        def to(self, _dev):
            return self

        def __call__(self, input_values, output_hidden_states=True):
            # Map spectral centroid proxy (zero-crossing rate) cleanly into 2D semantic space
            b = input_values.shape[0]
            diffs = (input_values[:, 1:] * input_values[:, :-1] < 0).float().mean(dim=1)
            h1 = torch.zeros((b, 4, 8), dtype=torch.float32)
            h2 = torch.zeros((b, 4, 8), dtype=torch.float32)
            h1[:, :, 0] = 1.0 - diffs.unsqueeze(1)
            h1[:, :, 1] = diffs.unsqueeze(1) * 5.0
            h2[:, :, 2] = diffs.unsqueeze(1) * 5.0
            h2[:, :, 3] = 1.0
            return SimpleNamespace(hidden_states=[h1, h2])

    ast_emb = ASTAudioEmbedder(device="cpu", batch_size=2)
    ast_emb._feature_extractor = FakeASTFeatureExtractor()
    ast_emb._model = FakeASTModel()

    cfg = SynthConfig.from_json(DEFAULT_CONFIG_PATH)
    sr = cfg.audio_contract.sample_rate
    t = np.linspace(0.0, 2.0, cfg.audio_contract.num_samples, endpoint=False, dtype=np.float32)

    p_real_low = tmp_path / "BS - Real Sub.SerumPreset"
    p_real_growl = tmp_path / "BS - Real Growl.SerumPreset"
    p_hyb = tmp_path / "HYB_W00_00001_VAR.SerumPreset"
    for p in (p_real_low, p_real_growl, p_hyb):
        p.write_bytes(b"mock")

    catalog_path = tmp_path / "catalog.json"
    catalog_path.write_text(
        json.dumps(
            {
                "real_bass_presets": [str(p_real_low), str(p_real_growl)],
                "all_presets": [str(p_real_low), str(p_real_growl), str(p_hyb)],
            }
        ),
        encoding="utf-8",
    )

    class MockHost:
        def __init__(self) -> None:
            self.cur = ""

        def load_preset(self, path: Path) -> bool:
            self.cur = Path(path).name
            return True

        def render_note(self, contract: AudioContract, midi_note: int | None = None, normalize: bool = False) -> np.ndarray:
            if "Growl" in self.cur:
                return (0.5 * np.sin(2.0 * np.pi * 65.41 * t) + 0.5 * np.sin(2.0 * np.pi * 1200.0 * t)).astype(np.float32)
            return np.sin(2.0 * np.pi * 55.0 * t).astype(np.float32)

    idx_path = tmp_path / "ast_index.npz"
    idx = build_preset_index(
        output_path=idx_path,
        config=cfg,
        embedder="ast",
        ast_embedder=ast_emb,
        host=MockHost(),  # type: ignore[arg-type]
        preset_manifest=catalog_path,
        real_only=True,
    )
    # Only the 2 real_bass_presets should be indexed (HYB_* excluded by real_only=True)
    assert len(idx) == 2
    assert idx.metadata["embedder"] == "ast"
    assert idx.metadata["real_only"] is True
    assert idx.embeddings.shape == (2, 16)

    # Pure AST retrieval through InverseSynthPipeline without checkpoint (blend=0.0)
    import soundfile as sf

    query_wav_path = tmp_path / "query.wav"
    q_audio = (0.5 * np.sin(2.0 * np.pi * 55.0 * t) + 0.5 * np.sin(2.0 * np.pi * 1250.0 * t)).astype(np.float32)
    sf.write(str(query_wav_path), q_audio, sr)

    pipe = InverseSynthPipeline(
        checkpoint_path=None,
        config=cfg,
        enable_synth_export=False,
        preset_index_path=idx_path,
        retrieval_blend=0.0,
        retrieval_top_k=2,
        ast_embedder=ast_emb,
        device="cpu",
    )
    out = pipe.run(
        audio_path=query_wav_path,
        output_preset_path=tmp_path / "out.SerumPreset",
        skip_separation=True,
        render_preview=False,
    )
    assert out.retrieved_presets[0]["preset_path"] == str(p_real_growl)


def test_ast_perceptual_refinement_and_discrete_moves(tmp_path: Path) -> None:
    """Verify ASTPerceptualSpectralDistance batching & discrete filter_type moves in refine_preset_audio."""
    from src.synth.refine import ASTPerceptualSpectralDistance, refine_preset_audio

    cfg = SynthConfig.from_json(DEFAULT_CONFIG_PATH)
    sr = cfg.audio_contract.sample_rate
    t = np.linspace(0.0, 2.0, cfg.audio_contract.num_samples, endpoint=False, dtype=np.float32)
    gate = np.where(t < 0.65, 1.0, np.exp(-(t - 0.65) * 30.0)).astype(np.float32)

    # Target audio uses discrete filter_type > 0.5 (formant resonance at 1100 Hz)
    target_audio = (
        (0.7 * np.sin(2.0 * np.pi * 55.0 * t) + 0.4 * np.sin(2.0 * np.pi * 1100.0 * t)) * gate
    ).astype(np.float32)

    class MockASTEmbedder:
        def __init__(self) -> None:
            self.batch_calls = 0

        def encode(self, audios, sample_rate: int = 44100, batch_size: int = 8) -> np.ndarray:
            if len(audios) > 1:
                self.batch_calls += 1
            rows = []
            for a in audios:
                spec = np.abs(np.fft.rfft(np.asarray(a, dtype=np.float32)[: int(0.65 * sr)])) ** 2
                freqs = np.fft.rfftfreq(int(0.65 * sr), 1.0 / sr)
                e_sub = float(spec[(freqs >= 30) & (freqs < 150)].sum())
                e_low = float(spec[(freqs >= 250) & (freqs < 700)].sum())
                e_mid = float(spec[(freqs >= 700) & (freqs < 1600)].sum())
                e_hi = float(spec[(freqs >= 1600) & (freqs < 5000)].sum())
                v = np.array([np.log1p(e_sub), np.log1p(e_low), np.log1p(e_mid), np.log1p(e_hi)], dtype=np.float32)
                rows.append(v / max(float(np.linalg.norm(v)), 1e-8))
            return np.stack(rows, axis=0)

    mock_ast = MockASTEmbedder()
    scorer = ASTPerceptualSpectralDistance(target_audio, mock_ast, sample_rate=sr)
    assert scorer.score(target_audio) < 1e-4
    wrong_audio = (
        (0.7 * np.sin(2.0 * np.pi * 55.0 * t) + 0.4 * np.sin(2.0 * np.pi * 3200.0 * t)) * gate
    ).astype(np.float32)
    b_scores = scorer.score_batch([target_audio, wrong_audio])
    assert b_scores[0] < b_scores[1]
    assert mock_ast.batch_calls >= 1

    # Mock synth where ONLY switching discrete `filter_type` >= 0.5 unlocks the 1100 Hz formant!
    class DiscreteFilterMockHost:
        def __init__(self) -> None:
            self.params = {p.name: 0.5 for p in cfg.parameters}
            self.params["filter_enable"] = 1.0
            self.params["filter_type"] = 0.0  # starts on wrong filter type!
            self.params["osc_b_enable"] = 0.0
            self.params["sub_enable"] = 1.0

        def load_preset(self, path: Path) -> bool:
            return True

        def get_schema_params(self, config: SynthConfig) -> dict[str, float]:
            return dict(self.params)

        def set_schema_params(self, config: SynthConfig, vals: dict[str, float]) -> None:
            self.params.update(vals)

        def render_note(
            self,
            contract: AudioContract,
            midi_note: int | None = None,
            note_duration_sec: float | None = None,
            normalize: bool = False,
        ) -> np.ndarray:
            ftype = float(self.params.get("filter_type", 0.0))
            freq = 1100.0 if ftype >= 0.5 else 3200.0
            sig = (0.7 * np.sin(2.0 * np.pi * 55.0 * t) + 0.4 * np.sin(2.0 * np.pi * freq * t)) * gate
            out = sig.astype(np.float32)
            if normalize:
                out = out / max(float(np.max(np.abs(out))), 1e-7) * 0.99
            return out

    p1 = tmp_path / "p1.SerumPreset"
    p2 = tmp_path / "p2.SerumPreset"
    p1.write_bytes(b"mock")
    p2.write_bytes(b"mock")

    host = DiscreteFilterMockHost()
    res = refine_preset_audio(
        host=host,  # type: ignore[arg-type]
        config=cfg,
        target_audio=target_audio,
        candidate_presets=[p1, p2],
        steps=40,
        seed=5,
        show_progress=False,
        ast_embedder=mock_ast,
        enable_discrete_moves=True,
    )
    assert res.metric_name == "ast+spectral"
    assert res.best_params["filter_type"] >= 0.5
    assert res.final_loss < res.initial_loss
    assert res.improvement_pct > 40.0














