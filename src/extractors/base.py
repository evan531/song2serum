"""Abstract base interface for Stage 1 stem extraction.

Keeping Stage 1 behind `StemExtractor` ensures V2 extractors (e.g.,
`AudioSepExtractor` for leads/chords) can be dropped in without changing
Stage 2 normalization or Stage 3 inference.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class ExtractionResult:
    """Output of Stage 1 stem isolation."""

    audio: np.ndarray  # float32, shape (num_samples,) or (channels, num_samples)
    sample_rate: int
    target: str
    source_path: Path
    metadata: dict[str, Any] = field(default_factory=dict)


class StemExtractor(ABC):
    """Abstract base class for isolating an instrument stem from a full mix."""

    @abstractmethod
    def extract(self, audio_path: Path | str, target: str = "bass") -> ExtractionResult:
        """Isolate `target` stem from `audio_path`.

        Args:
            audio_path: Path to an input audio file (WAV, FLAC, MP3, etc.).
            target: Target stem/instrument name (e.g. "bass" in V1; "lead",
                "chords", etc. in V2).

        Returns:
            ExtractionResult containing the isolated waveform, sample rate,
            and provenance metadata.
        """
