"""Stage 4: Serum 2 VST3 hosting, parameter inspection, and sharded dataset generation."""

from src.synth.host import SerumHost, apply_domain_randomization, discover_presets

__all__ = ["SerumHost", "apply_domain_randomization", "discover_presets"]
