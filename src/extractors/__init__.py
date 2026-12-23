"""Stage 1: Stem isolation extractors (V1: Demucs bass, extensible to V2 AudioSep)."""

from src.extractors.base import ExtractionResult, StemExtractor
from src.extractors.demucs_bass import DemucsBassExtractor

__all__ = ["ExtractionResult", "StemExtractor", "DemucsBassExtractor"]
