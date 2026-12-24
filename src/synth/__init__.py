"""Stage 4: Serum 2 VST3 hosting, parameter inspection, and sharded dataset generation."""

from src.synth.host import SerumHost, apply_domain_randomization, discover_presets
from src.synth.preset_index import PresetIndex, PresetMatch
from src.synth.refine import (
    MultiResolutionSpectralDistance,
    RefinementResult,
    refine_preset_audio,
)
from src.synth.serum_preset import raw_state_to_serumpreset, serumpreset_to_raw_state

__all__ = [
    "MultiResolutionSpectralDistance",
    "PresetIndex",
    "PresetMatch",
    "RefinementResult",
    "SerumHost",
    "apply_domain_randomization",
    "discover_presets",
    "raw_state_to_serumpreset",
    "refine_preset_audio",
    "serumpreset_to_raw_state",
]
