# Serum Inverse Synth (`song2serum`)

A modular, 4-stage audio-to-Serum-2 inverse synthesizer. Given an input song or isolated stem, it extracts the target instrument, normalizes it into a strict Dry One-Shot, predicts Serum 2 VST3 parameters with a neural network, and exports a `.SerumPreset` + `.params.json` sidecar (plus an A/B preview render).

- **V1 Target:** Monophonic Bass (`configs/bass_v1.json`)
- **V2 Extensible:** Swap Stage 1 (`StemExtractor`) for `AudioSepExtractor` and add new schemas (`configs/lead_v2.json`, `configs/chords_v2.json`) without changing the model or training code.

---

## 4-Stage Architecture

1. **Stage 1 — Stem Extraction (`src/extractors/`)**
   - Abstract `StemExtractor` interface.
   - V1 ships with `DemucsBassExtractor` (`htdemucs`) to isolate the bass stem from full mixes.
2. **Stage 2 — Normalization (`src/audio/normalize.py`)**
   - `BassOneShotNormalizer` enforces the strict **Dry One-Shot Contract**:
     - **44,100 Hz**, **2.0 seconds** (88,200 samples), **mono**, **peak-normalized** (`<= 1.0`), pitch-normalized to **C2 (MIDI 36)**.
3. **Stage 3 — Neural Inverse Synth (`src/model/`)**
   - `AudioEncoder` (Log-Mel spectrogram CNN) -> `SerumParamHead` (config-driven continuous + categorical heads) -> `InverseSynthModel`.
   - Trained on Google Colab GPU from WebDataset-style `.tar` FLAC shards.
4. **Stage 4 — Local Serum 2 Synthesis & Export (`src/synth/`)**
   - `SerumHost` hosts `Serum2.vst3` locally on Windows via `pedalboard` (default) or `dawdreamer`.
   - Generates sharded FLAC + JSON training datasets with seed preset mutation and domain randomization, and exports predicted presets + C2 preview WAVs.

---

## Windows Local Setup

### 1. Create a virtual environment & install dependencies

Requires Python 3.11–3.14.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[local]"
```

Optional extras:
- High-accuracy pitch trackers (Stage 2): `pip install -e ".[pitch]"` (`basic-pitch`, `torchcrepe`)
- Alternative VST3 host: `pip install -e ".[dawdreamer]"`
- Tests: `pip install -e ".[dev]"`

### 2. Configure `.env`

Copy `.env.example` to `.env` and verify your local Serum 2 VST3 and preset paths:

```powershell
Copy-Item .env.example .env
```

```env
SERUM_VST_PATH=C:\Program Files\Common Files\VST3\Serum2.vst3\Contents\x86_64-win\Serum2.vst3
PRESETS_DIR=C:\Users\evanp\OneDrive\Documents\Xfer\Serum 2 Presets\Presets
DATASET_OUTPUT_DIR=data/shards
CHECKPOINT_DIR=checkpoints
```

---

## Step 1: Inspect & Bind Serum 2 VST3 Parameters

Verify that the parameter names in `configs/bass_v1.json` match your local Serum 2 VST3 build and write the exact `vst_index` values into the schema:

```powershell
python -m src.synth.inspect_vst --match-config configs/bass_v1.json --write-indices
```

To dump all exposed Serum 2 VST3 parameters to a file for reference:

```powershell
python -m src.synth.inspect_vst --output serum2_params.json
```

---

## Step 2: Generate Sharded Training Dataset (Local Windows)

Render mutated seed presets through Serum 2 into lossless FLAC + JSON `.tar` shards (never loose WAV files):

```powershell
python -m src.synth.dataset_gen `
  --config configs/bass_v1.json `
  --num-samples 25000 `
  --samples-per-shard 2500 `
  --domain-rand-prob 0.35
```

This writes `shard_00000.tar`, `shard_00001.tar`, ... and `manifest.json` to `DATASET_OUTPUT_DIR` (`data/shards/`).

---

## Step 3: Train on Google Colab GPU

1. Upload your `.tar` shards from `data/shards/` to Google Drive (e.g., `MyDrive/song2serum/data/shards/`).
2. Open [`notebooks/colab_train.ipynb`](notebooks/colab_train.ipynb) in Google Colab with a GPU runtime (T4 / L4 / A100).
3. Update the Drive paths in Cell 2 and run all cells. The notebook copies `.tar` shards to local Colab SSD (`/content/data/shards`) for fast I/O and runs:

```bash
python -m src.model.train \
  --shards-dir /content/data/shards \
  --config configs/bass_v1.json \
  --checkpoint-dir "$DRIVE_CHECKPOINT_DIR" \
  --epochs 50 \
  --batch-size 64
```

4. Download `best.pt` from Google Drive into your local `checkpoints/` folder.

---

## Step 4: End-to-End Inference (Local Windows)

Run all 4 stages on a full song to produce a Serum 2 preset, `.params.json` sidecar, normalized input one-shot WAV, and rendered C2 preview WAV:

```powershell
python -m src.pipeline `
  --input path\to\song.wav `
  --checkpoint checkpoints\best.pt `
  --output outputs\pred.SerumPreset
```

Useful flags:
- `--skip-separation`: Input is already an isolated bass stem or one-shot (skips Demucs).
- `--no-preview`: Skip writing `*_input_oneshot.wav` and `*_preview.wav`.
- `--no-vst`: Predict parameters and write `.params.json` without loading `Serum2.vst3`.
- `--pitch-backend {auto,basic-pitch,crepe,pyin,autocorr}`: Choose Stage 2 pitch detector.

---

## Repository Layout

```text
song2serum/
├── configs/
│   └── bass_v1.json           # Config-driven V1 bass parameter schema
├── notebooks/
│   └── colab_train.ipynb      # Thin Google Colab GPU training runner
├── src/
│   ├── config.py              # EnvSettings, AudioContract, ParamSpec, SynthConfig
│   ├── pipeline.py            # End-to-end 4-stage InverseSynthPipeline + CLI
│   ├── extractors/            # Stage 1: StemExtractor ABC & DemucsBassExtractor
│   ├── audio/                 # Stage 2: BassOneShotNormalizer & contract validation
│   ├── model/                 # Stage 3: AudioEncoder, SerumParamHead, InverseSynthModel, train.py
│   └── synth/                 # Stage 4: SerumHost, inspect_vst.py, dataset_gen.py
├── .env.example
└── pyproject.toml
```
