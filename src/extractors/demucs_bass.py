"""V1 Bass Stem Extractor powered by Demucs (`htdemucs`)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.extractors.base import ExtractionResult, StemExtractor


def load_audio_file(audio_path: Path) -> tuple[np.ndarray, int]:
    """Load an audio file as float32 array of shape (channels, samples)."""
    path = Path(audio_path)
    if not path.exists():
        raise FileNotFoundError(f"Audio file not found: {path}")

    # Prefer soundfile for WAV/FLAC/OGG; fall back to torchaudio or librosa for MP3/M4A.
    try:
        import soundfile as sf

        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
        # soundfile returns (samples, channels) -> transpose to (channels, samples)
        return data.T.astype(np.float32, copy=False), int(sr)
    except Exception:
        pass

    try:
        import torchaudio

        wav, sr = torchaudio.load(str(path))
        return wav.numpy().astype(np.float32, copy=False), int(sr)
    except Exception:
        pass

    try:
        import librosa

        data, sr = librosa.load(str(path), sr=None, mono=False)
        if data.ndim == 1:
            data = data[np.newaxis, :]
        return data.astype(np.float32, copy=False), int(sr)
    except Exception as exc:
        raise RuntimeError(
            f"Unable to load audio file '{path}'. Install `soundfile`, `torchaudio`, or `librosa`."
        ) from exc


class DemucsBassExtractor(StemExtractor):
    """Isolates the bass stem (or any htdemucs stem) using Demucs `htdemucs`."""

    def __init__(
        self,
        model_name: str = "htdemucs",
        device: str | None = None,
        shifts: int = 1,
        overlap: float = 0.25,
        seed: int = 0,
    ) -> None:
        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.shifts = shifts
        self.overlap = overlap
        self.seed = int(seed)
        self._model: Any = None

    def _load_model(self) -> Any:
        if self._model is not None:
            return self._model
        try:
            from demucs.pretrained import get_model
        except ImportError as exc:
            raise ImportError(
                "Demucs is required for DemucsBassExtractor. "
                "Install it with: pip install demucs"
            ) from exc

        model = get_model(self.model_name)
        model.to(self.device)
        model.eval()
        self._model = model
        return model

    def extract(self, audio_path: Path | str, target: str = "bass") -> ExtractionResult:
        """Extract the specified Demucs stem (default: `bass`) from `audio_path`."""
        path = Path(audio_path)
        model = self._load_model()

        sources: list[str] = list(model.sources)
        is_bass_full = target == "bass_full"
        if is_bass_full:
            if "bass" not in sources or "other" not in sources:
                raise ValueError(
                    f"Target 'bass_full' requires 'bass' and 'other' stems; got {sources}"
                )
        elif target not in sources:
            raise ValueError(
                f"Target '{target}' not supported by Demucs model '{self.model_name}'. "
                f"Available stems: {sources + ['bass_full']}"
            )

        wav_np, sr = load_audio_file(path)
        model_sr = int(model.samplerate)
        model_channels = int(model.audio_channels)

        # Match channel count expected by htdemucs (typically 2 channels / stereo)
        if wav_np.shape[0] == 1 and model_channels == 2:
            wav_np = np.repeat(wav_np, 2, axis=0)
        elif wav_np.shape[0] > model_channels:
            wav_np = wav_np[:model_channels]

        # Resample if needed using scipy (always available)
        if sr != model_sr:
            from math import gcd
            from scipy.signal import resample_poly

            g = gcd(sr, model_sr)
            wav_np = resample_poly(wav_np, model_sr // g, sr // g, axis=-1).astype(
                np.float32
            )
            sr = model_sr

        from demucs.apply import apply_model

        mix_tensor = torch.from_numpy(wav_np).unsqueeze(0).to(self.device)
        fork_devices = (
            [mix_tensor.device]
            if mix_tensor.device.type == "cuda"
            else []
        )
        with torch.no_grad(), torch.random.fork_rng(devices=fork_devices):
            torch.manual_seed(self.seed)
            # Output shape: (batch=1, num_sources, channels, samples)
            estimates = apply_model(
                model,
                mix_tensor,
                device=self.device,
                shifts=self.shifts,
                split=True,
                overlap=self.overlap,
                progress=False,
            )

        if is_bass_full:
            from scipy.signal import butter, sosfiltfilt

            bass_audio = estimates[0, sources.index("bass")].detach().cpu().numpy().astype(np.float32)
            other_audio = estimates[0, sources.index("other")].detach().cpu().numpy().astype(np.float32)
            # Keep mid/high synth harmonics (>220 Hz) from `other` alongside the sub/low `bass` stem
            sos = butter(4, 220.0 / (0.5 * sr), btype="high", output="sos")
            other_hp = sosfiltfilt(sos, other_audio, axis=-1).astype(np.float32)
            stem_audio = (bass_audio + other_hp).astype(np.float32)
        else:
            stem_idx = sources.index(target)
            stem_audio = estimates[0, stem_idx].detach().cpu().numpy().astype(np.float32)

        return ExtractionResult(
            audio=stem_audio,
            sample_rate=sr,
            target=target,
            source_path=path,
            metadata={
                "extractor": "DemucsBassExtractor",
                "model_name": self.model_name,
                "device": self.device,
                "available_sources": sources,
            },
        )
