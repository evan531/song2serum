# Serum Inverse Synth (`song2serum`)

A modular, 4-stage audio-to-Serum-2 inverse synthesizer. Given an input song or isolated stem, it extracts the target instrument, normalizes it into a strict Dry One-Shot, predicts Serum 2 VST3 parameters with a neural network, and exports a `.SerumPreset` + `.params.json` sidecar (plus an A/B preview render).

- **V1 Target:** Monophonic Bass (`configs/bass_v1.json`)
- **V2 Extensible:** Swap Stage 1 (`StemExtractor`) for `AudioSepExtractor` and add new schemas (`configs/lead_v2.json`, `configs/chords_v2.json`) without changing the model or training code.

---

## 4-Stage Architecture

1. **Stage 1 — Stem Extraction (`src/extractors/`)**
   - Abstract `StemExtractor` interface.
   - V1 ships with `DemucsBassExtractor` (`htdemucs`) supporting `bass` and `bass_full` (`bass + highpass(other, 220 Hz)` to preserve synth bass mid/high growl harmonics).
2. **Stage 2 — Normalization (`src/audio/normalize.py`)**
   - `BassOneShotNormalizer` auto-slices the cleanest single bass hit (or uses manual `--start-sec` / `--slice-duration`) and enforces the **Dry One-Shot Contract**:
     - **44,100 Hz**, **2.0 seconds** (88,200 samples), **mono**, **peak-normalized** (`0.99`), optional polyphase pitch-normalization to **C2 (MIDI 36)** (or pitch-preserved with matched MIDI playback via `--no-pitch-shift`).
3. **Stage 3 — Neural Inverse Synth & Preset Retrieval (`src/model/`)**
   - `AudioEncoder` (Log-Mel spectrogram 2D ResNet) -> `SerumParamHead` (config-driven continuous + categorical heads) -> `InverseSynthModel`, trained on Google Colab GPU from `.tar` FLAC shards.
   - `AcousticAudioEmbedder` (plus optional `ClapAudioEmbedder`) indexes your real `.SerumPreset` library for similarity retrieval so wavetables, LFO shapes, and FX racks are preserved.
4. **Stage 4 — Local Serum 2 Synthesis, Refinement & Export (`src/synth/`)**
   - `SerumHost` hosts `Serum2.vst3` locally on Windows via `pedalboard` (default) or `dawdreamer` with native `.SerumPreset` load & export (`serum_preset.py`).
   - Optional closed-loop **Serum-in-the-Loop spectral refinement** (`refine.py`) tunes schema knobs, Macros 1–4, Filter 2, and FX main parameters directly against your target audio.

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
SERUM_PLUGIN_NAME=Serum 2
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
python -m src.synth.inspect_vst --output data/serum2_params.json
```

---

## Step 1b: Expand the Native `.SerumPreset` Library (Recommended)

Screen your `PRESETS_DIR` for all explicit bass presets plus bass-capable Factory/pack synths, breed acoustically unique CBOR module hybrids (`Oscillator` / `VoiceFilter` / `FXRack` / `Macro` swaps verified live through Serum 2), write `data/expanded_presets/catalog.json`, and save an updated acoustic `PresetIndex` in a single parallel pass:

```powershell
python -m src.synth.expand_presets `
  --config configs/bass_v1.json `
  --output-dir data\expanded_presets `
  --target-hybrids 1500 `
  --dedup-threshold 0.975 `
  --workers 6 `
  --save-acoustic-index data\preset_index_acoustic.npz
```

*(Hybrid `.SerumPreset` files live in `data/expanded_presets/` and are gitignored.)*

---

## Step 2: Generate Sharded Training Dataset (Local Windows)

Render mutated seed `.SerumPreset` files in parallel through Serum 2 into lossless FLAC + JSON `.tar` shards (never loose WAV files). Passing `--preset-manifest data\expanded_presets\catalog.json` uses the full expanded catalog with a **preset-disjoint train/val split** (`train_*.tar` / `val_*.tar`), clean seed anchors, and optional bass-register pitch augmentation (`--pitch-aug-prob 0.5`):

```powershell
python -m src.synth.dataset_gen `
  --config configs/bass_v1.json `
  --preset-manifest data\expanded_presets\catalog.json `
  --output-dir data\shards_30k `
  --num-samples 30000 `
  --samples-per-shard 2550 `
  --mutations-per-preset 15 `
  --val-preset-fraction 0.15 `
  --include-clean-seeds `
  --pitch-aug-prob 0.5 `
  --midi-min 28 `
  --midi-max 43 `
  --workers 6 `
  --domain-rand-prob 0.35
```

This writes `train_w*.tar`, `val_w*.tar`, and `manifest.json` to `data\shards_30k\` (~2.6 GB for 30k samples).

---

## Step 3: Train on Google Colab GPU

1. Upload your `.tar` shards **and `manifest.json`** from `data/shards_30k/` to Google Drive (e.g., `MyDrive/song2serum/data/shards/`).
2. Open [`notebooks/colab_train.ipynb`](notebooks/colab_train.ipynb) in Google Colab with a GPU runtime (L4 / T4 / A100).
3. Update the Drive paths in Cell 2 and run all cells. The notebook copies `.tar` shards + `manifest.json` to local Colab SSD (`/content/data/shards`), caches log-mel spectrograms in RAM, automatically respects preset-disjoint train/val splits, and runs:

```bash
python -m src.model.train \
  --shards-dir /content/data/shards \
  --config configs/bass_v1.json \
  --checkpoint-dir "$DRIVE_CHECKPOINT_DIR" \
  --epochs 35 \
  --batch-size 256 \
  --patience 10 \
  --warmup-epochs 3 \
  --weight-decay 0.01 \
  --dropout 0.35 \
  --conv-dropout 0.15 \
  --channels 32,64,128,256 \
  --cache-mels
```

4. Download `best.pt` from Google Drive into your local `checkpoints/` folder (full metrics are also saved to `training_history.json`).

---

## Step 4: Build or Rebuild the Local Preset Index (Recommended)

Build a pretrained **AST (`MIT/ast-finetuned-audioset-10-10-0.4593`)** perceptual preset index over your real bass `.SerumPreset` library (`--real-only` excludes noisy random hybrids and non-bass leads/hoovers; AST is 100% cross-pitch invariant so a single C2 render covers all bass notes):

```powershell
python -m src.synth.preset_index `
  --preset-manifest data\expanded_presets\catalog.json `
  --embedder ast `
  --real-only `
  --workers 6 `
  --encode-batch-size 8 `
  --output data\preset_index_ast.npz
```

*(For ultra-fast zero-download indexing, pass `--embedder acoustic --midi-notes 28,32,36 --output data\preset_index_acoustic.npz`.)*

---

## Step 5: End-to-End Inference (Local Windows)

### A. Clean Solo Bass / Isolated Stem / One-Shot (Fastest & Cleanest)

Use `--skip-separation` when your input is already a solo bass clip, bass bounce, or sample (skips Demucs). Using `--no-pitch-shift` keeps your input timbre untouched and plays Serum 2 at the detected MIDI note during refinement and preview rendering:

```powershell
python -m src.pipeline `
  --input "path\to\clean_bass.wav" `
  --skip-separation `
  --no-pitch-shift `
  --checkpoint checkpoints\best.pt `
  --preset-index data\preset_index_acoustic.npz `
  --blend 0.25 `
  --refine-steps 80 `
  --output outputs\predicted_clean_bass.SerumPreset
```

*(Tip: If you want pure preset retrieval + closed-loop refinement without neural knob blending, set `--blend 0.0` — you can also omit `--checkpoint` in that mode. If the input bass is very far from C2, try omitting `--no-pitch-shift` so Stage 2 polyphase-resamples it to C2 before matching.)*

### B. Full Song Mix

Use `--target bass_full` to isolate bass + synth-bass mid/high growl harmonics from a full track:

```powershell
python -m src.pipeline `
  --input "path\to\song_clip.wav" `
  --target bass_full `
  --no-pitch-shift `
  --checkpoint checkpoints\best.pt `
  --preset-index data\preset_index_acoustic.npz `
  --blend 0.25 `
  --refine-steps 80 `
  --output outputs\predicted_bass.SerumPreset
```

If automatic single-hit slicing picks the wrong spot in a busy clip, slice a specific note manually with `--start-sec` and `--slice-duration`:

```powershell
python -m src.pipeline `
  --input "path\to\song_clip.wav" `
  --target bass_full `
  --no-pitch-shift `
  --start-sec 0.25 `
  --slice-duration 1.0 `
  --checkpoint checkpoints\best.pt `
  --preset-index data\preset_index_acoustic.npz `
  --blend 0.25 `
  --refine-steps 80 `
  --output outputs\predicted_bass.SerumPreset
```

### Generated Output Files

For `--output outputs\predicted_bass.SerumPreset`, the pipeline writes:
- `predicted_bass.SerumPreset` — DAW-loadable native Serum 2 preset
- `predicted_bass.params.json` — Predicted parameters, retrieved matches, and refinement metrics
- `predicted_bass_input_oneshot.wav` — Normalized 2.0s input bass one-shot (what the model/refiner listened to)
- `predicted_bass_preview.wav` — Final Serum 2 render of the exported preset (for direct A/B against `_input_oneshot.wav`)
- `predicted_bass_preview_rank2.wav` / `_rank3.wav` — Runner-up retrieved preset previews
- `predicted_bass_extracted_stem.wav` — Raw Stage 1 separated stem (when `--skip-separation` is not set)

### Key CLI Flags

- `--skip-separation`: Skip Demucs stem separation (use on solo bass stems or one-shots).
- `--target {bass,bass_full}`: Stem extraction mode for full mixes (`bass_full` preserves synth bass upper harmonics).
- `--no-pitch-shift` / `--pitch-shift-mode {resample,none,phase_vocoder}`: Keep original pitch (and match MIDI note in Stage 4) or pitch-shift to C2.
- `--start-sec FLOAT` / `--slice-duration FLOAT`: Manually slice a specific bass hit (max 2.0s).
- `--preset-index PATH`: Enable similarity retrieval from a `.npz` index (`data\preset_index_acoustic.npz`).
- `--blend FLOAT`: Blend between retrieved preset knobs (`0.0`) and neural prediction (`1.0`, default `0.5`).
- `--top-k INT`: Number of top retrieved presets to audition/compete in refinement (default `12` when `--refine-steps > 0`, else `3`).
- `--real-preset-fraction FLOAT`: Minimum fraction of retrieved slots reserved for real human-designed presets vs `HYB_*` hybrids (default `0.5`; `1.0` = real presets only).
- `--refine-steps INT`: Closed-loop Serum-in-the-Loop spectral/perceptual refinement iterations (e.g., `50`–`80`; `0` disables).
- `--perceptual-metric {auto,ast,spectral}`: Refinement objective (`auto` uses AST + spectral hybrid whenever `--preset-index` is AST, else `spectral`).
- `--no-preview`: Skip writing WAV preview files.
- `--no-vst`: Predict parameters and write `.params.json` without loading `Serum2.vst3`.
- `--pitch-backend {auto,basic-pitch,crepe,pyin,autocorr}`: Choose Stage 2 pitch detector.

---

## Repository Layout

```text
song2serum/
├── configs/
│   └── bass_v1.json           # Config-driven V1 bass parameter schema (26 Serum 2 params)
├── notebooks/
│   └── colab_train.ipynb      # Thin Google Colab GPU training runner
├── src/
│   ├── config.py              # EnvSettings, AudioContract, ParamSpec, SynthConfig
│   ├── pipeline.py            # End-to-end 4-stage InverseSynthPipeline + CLI
│   ├── extractors/            # Stage 1: StemExtractor ABC & DemucsBassExtractor
│   ├── audio/                 # Stage 2: BassOneShotNormalizer & contract validation
│   ├── model/                 # Stage 3: AudioEncoder, SerumParamHead, train.py, acoustic/CLAP embedders
│   └── synth/                 # Stage 4: SerumHost, serum_preset.py, expand_presets.py, dataset_gen.py, preset_index.py, refine.py
├── tests/                     # Automated pytest suite
├── .env.example
└── pyproject.toml
```
