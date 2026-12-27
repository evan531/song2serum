"""Stage 4: Serum 2 VST3 hosting, parameter inspection, and sharded dataset generation."""

from typing import Any

from src.synth.host import (
    SerumHost,
    apply_domain_randomization,
    discover_presets,
    evaluate_bass_audio_quality,
    load_preset_manifest,
)
from src.synth.preset_index import PresetIndex, PresetMatch
from src.synth.refine import (
    MultiResolutionSpectralDistance,
    RefinementResult,
    refine_preset_audio,
)
from src.synth.serum_preset import (
    PRESET_MODULE_GROUPS,
    crossover_serumpresets,
    raw_state_to_serumpreset,
    serumpreset_to_raw_state,
)


def __getattr__(name: str) -> Any:
    # Lazily expose CLI module symbols so `python -m src.synth.expand_presets` avoids runpy warnings
    if name in ("PresetExpansionResult", "expand_preset_library"):
        from src.synth import expand_presets

        return getattr(expand_presets, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "MultiResolutionSpectralDistance",
    "PRESET_MODULE_GROUPS",
    "PresetExpansionResult",
    "PresetIndex",
    "PresetMatch",
    "RefinementResult",
    "SerumHost",
    "apply_domain_randomization",
    "crossover_serumpresets",
    "discover_presets",
    "evaluate_bass_audio_quality",
    "expand_preset_library",
    "load_preset_manifest",
    "raw_state_to_serumpreset",
    "refine_preset_audio",
    "serumpreset_to_raw_state",
]
