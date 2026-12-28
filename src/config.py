"""Shared configuration and schema loading for Serum Inverse Synth.

Loads environment paths from `.env` (using `pathlib.Path`) and parses
parameter schemas from `configs/*.json` so no parameter counts or VST indices
are ever hardcoded in model, dataset, or synth modules.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - optional fallback if dotenv not installed
    def load_dotenv(*_args: Any, **_kwargs: Any) -> bool:
        return False


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "bass_v1.json"

DEFAULT_SERUM_VST_PATH = Path(
    r"C:\Program Files\Common Files\VST3\Serum2.vst3\Contents\x86_64-win\Serum2.vst3"
)
DEFAULT_SERUM_PLUGIN_NAME = "Serum 2"
DEFAULT_PRESETS_DIR = Path(
    r"C:\Users\evanp\OneDrive\Documents\Xfer\Serum 2 Presets\Presets"
)
DEFAULT_DATASET_DIR = REPO_ROOT / "data" / "shards"
DEFAULT_CHECKPOINT_DIR = REPO_ROOT / "checkpoints"


@dataclass(frozen=True)
class EnvSettings:
    """Resolved local environment paths."""

    serum_vst_path: Path
    presets_dir: Path
    dataset_output_dir: Path
    checkpoint_dir: Path
    serum_plugin_name: str = DEFAULT_SERUM_PLUGIN_NAME

    @classmethod
    def from_env(cls, env_file: Path | None = None) -> "EnvSettings":
        target_env = env_file or (REPO_ROOT / ".env")
        if target_env.exists():
            load_dotenv(dotenv_path=target_env, override=False)

        def _resolve_path(env_key: str, default: Path) -> Path:
            raw = os.environ.get(env_key, "").strip()
            if not raw:
                return default
            p = Path(raw)
            return p if p.is_absolute() else (REPO_ROOT / p)

        return cls(
            serum_vst_path=_resolve_path("SERUM_VST_PATH", DEFAULT_SERUM_VST_PATH),
            presets_dir=_resolve_path("PRESETS_DIR", DEFAULT_PRESETS_DIR),
            dataset_output_dir=_resolve_path("DATASET_OUTPUT_DIR", DEFAULT_DATASET_DIR),
            checkpoint_dir=_resolve_path("CHECKPOINT_DIR", DEFAULT_CHECKPOINT_DIR),
            serum_plugin_name=os.environ.get(
                "SERUM_PLUGIN_NAME", DEFAULT_SERUM_PLUGIN_NAME
            ).strip()
            or DEFAULT_SERUM_PLUGIN_NAME,
        )


@dataclass(frozen=True)
class AudioContract:
    """Strict Stage 2 -> Stage 3 Dry One-Shot audio contract."""

    sample_rate: int = 44100
    duration_sec: float = 2.0
    channels: int = 1
    target_midi_note: int = 36
    target_note_name: str = "C2"
    note_duration_sec: float = 1.4
    midi_velocity: int = 100

    @property
    def num_samples(self) -> int:
        return int(round(self.sample_rate * self.duration_sec))


@dataclass(frozen=True)
class ParamSpec:
    """Specification of a single Serum 2 VST3 parameter."""

    name: str
    vst_param_name: str
    type: Literal["continuous", "categorical"]
    vst_index: int | None = None
    value_range: tuple[float, float] = (0.0, 1.0)
    num_classes: int | None = None
    mutation_sigma: float = 0.2
    mutation_prob: float = 0.25
    gated_by: str | None = None
    active_when: tuple[str, float] | None = None
    loss_weight: float = 1.0

    def __post_init__(self) -> None:
        if self.type not in ("continuous", "categorical"):
            raise ValueError(f"Unsupported param type for '{self.name}': {self.type}")
        if self.type == "categorical" and (self.num_classes is None or self.num_classes < 2):
            raise ValueError(
                f"Categorical param '{self.name}' must define num_classes >= 2."
            )
        lo, hi = self.value_range
        if not (0.0 <= lo <= hi <= 1.0):
            raise ValueError(
                f"Param '{self.name}' range {self.value_range} must be within [0.0, 1.0]."
            )
        if self.loss_weight <= 0.0:
            raise ValueError(
                f"Param '{self.name}' loss_weight must be positive, got {self.loss_weight}."
            )

    def normalized_to_class(self, value: float) -> int:
        """Quantize a normalized [0.0, 1.0] VST parameter value to a class index."""
        if self.type != "categorical" or self.num_classes is None:
            raise TypeError(f"Param '{self.name}' is not categorical.")
        lo, hi = self.value_range
        span = max(hi - lo, 1e-8)
        scaled = (float(value) - lo) / span
        scaled = min(max(scaled, 0.0), 1.0)
        return int(min(round(scaled * (self.num_classes - 1)), self.num_classes - 1))

    def class_to_normalized(self, class_idx: int) -> float:
        """Map a categorical class index back to a normalized [0.0, 1.0] VST value."""
        if self.type != "categorical" or self.num_classes is None:
            raise TypeError(f"Param '{self.name}' is not categorical.")
        lo, hi = self.value_range
        idx = min(max(int(class_idx), 0), self.num_classes - 1)
        if self.num_classes == 1:
            return lo
        return lo + (idx / (self.num_classes - 1)) * (hi - lo)


@dataclass(frozen=True)
class SynthConfig:
    """Config-driven parameter schema loaded from `configs/*.json`."""

    schema_version: str
    instrument: str
    description: str
    audio_contract: AudioContract
    parameters: tuple[ParamSpec, ...]
    preset_filter_keywords: tuple[str, ...] = field(default_factory=tuple)
    preset_exclude_keywords: tuple[str, ...] = field(default_factory=tuple)

    @property
    def continuous_params(self) -> tuple[ParamSpec, ...]:
        return tuple(p for p in self.parameters if p.type == "continuous")

    @property
    def categorical_params(self) -> tuple[ParamSpec, ...]:
        return tuple(p for p in self.parameters if p.type == "categorical")

    @property
    def num_continuous(self) -> int:
        return len(self.continuous_params)

    @property
    def num_categorical(self) -> int:
        return len(self.categorical_params)

    def param_by_name(self, name: str) -> ParamSpec:
        for p in self.parameters:
            if p.name == name:
                return p
        raise KeyError(f"Unknown parameter name: {name}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "instrument": self.instrument,
            "description": self.description,
            "audio_contract": {
                "sample_rate": self.audio_contract.sample_rate,
                "duration_sec": self.audio_contract.duration_sec,
                "channels": self.audio_contract.channels,
                "target_midi_note": self.audio_contract.target_midi_note,
                "target_note_name": self.audio_contract.target_note_name,
                "note_duration_sec": self.audio_contract.note_duration_sec,
                "midi_velocity": self.audio_contract.midi_velocity,
            },
            "preset_filter_keywords": list(self.preset_filter_keywords),
            "preset_exclude_keywords": list(self.preset_exclude_keywords),
            "parameters": [
                {
                    "name": p.name,
                    "vst_param_name": p.vst_param_name,
                    "vst_index": p.vst_index,
                    "type": p.type,
                    "range": list(p.value_range),
                    **(
                        {"num_classes": p.num_classes, "mutation_prob": p.mutation_prob}
                        if p.type == "categorical"
                        else {"mutation_sigma": p.mutation_sigma}
                    ),
                    **({"gated_by": p.gated_by} if p.gated_by else {}),
                    **(
                        {"active_when": [p.active_when[0], p.active_when[1]]}
                        if p.active_when is not None
                        else {}
                    ),
                    **({"loss_weight": p.loss_weight} if p.loss_weight != 1.0 else {}),
                }
                for p in self.parameters
            ],
        }

    @classmethod
    def from_json(cls, path: Path | str) -> "SynthConfig":
        config_path = Path(path)
        raw = json.loads(config_path.read_text(encoding="utf-8"))
        contract_raw = raw.get("audio_contract", {})
        contract = AudioContract(
            sample_rate=int(contract_raw.get("sample_rate", 44100)),
            duration_sec=float(contract_raw.get("duration_sec", 2.0)),
            channels=int(contract_raw.get("channels", 1)),
            target_midi_note=int(contract_raw.get("target_midi_note", 36)),
            target_note_name=str(contract_raw.get("target_note_name", "C2")),
            note_duration_sec=float(contract_raw.get("note_duration_sec", 1.4)),
            midi_velocity=int(contract_raw.get("midi_velocity", 100)),
        )
        params: list[ParamSpec] = []
        seen_names: set[str] = set()
        for entry in raw.get("parameters", []):
            name = str(entry["name"])
            if name in seen_names:
                raise ValueError(f"Duplicate parameter name in config: {name}")
            seen_names.add(name)
            r = entry.get("range", [0.0, 1.0])
            raw_aw = entry.get("active_when")
            active_when = (
                (str(raw_aw[0]), float(raw_aw[1]))
                if isinstance(raw_aw, (list, tuple)) and len(raw_aw) == 2
                else None
            )
            params.append(
                ParamSpec(
                    name=name,
                    vst_param_name=str(entry.get("vst_param_name", name)),
                    type=entry["type"],
                    vst_index=entry.get("vst_index"),
                    value_range=(float(r[0]), float(r[1])),
                    num_classes=entry.get("num_classes"),
                    mutation_sigma=float(entry.get("mutation_sigma", 0.2)),
                    mutation_prob=float(entry.get("mutation_prob", 0.25)),
                    gated_by=entry.get("gated_by"),
                    active_when=active_when,
                    loss_weight=float(entry.get("loss_weight", 1.0)),
                )
            )
        if not params:
            raise ValueError(f"Config '{config_path}' must define at least one parameter.")

        return cls(
            schema_version=str(raw.get("schema_version", "1.0")),
            instrument=str(raw.get("instrument", "bass")),
            description=str(raw.get("description", "")),
            audio_contract=contract,
            parameters=tuple(params),
            preset_filter_keywords=tuple(
                str(k).lower() for k in raw.get("preset_filter_keywords", [])
            ),
            preset_exclude_keywords=tuple(
                str(k).lower() for k in raw.get("preset_exclude_keywords", [])
            ),
        )
