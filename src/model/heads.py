"""Config-driven Serum parameter prediction heads, full inverse synth model, and loss."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import SynthConfig
from src.model.encoder import AudioEncoder


class SerumParamHead(nn.Module):
    """Dynamically constructed multi-task head for continuous + categorical Serum parameters.

    Optionally accepts an external conditioning vector (`condition_dim > 0`) for future
    multi-instrument conditioning (V2).
    """

    def __init__(
        self,
        config: SynthConfig,
        latent_dim: int = 256,
        condition_dim: int = 0,
        hidden_dim: int = 256,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.config = config
        self.latent_dim = int(latent_dim)
        self.condition_dim = int(condition_dim)
        self.hidden_dim = int(hidden_dim)
        self.dropout = float(dropout)

        in_dim = self.latent_dim + self.condition_dim
        self.trunk = nn.Sequential(
            nn.Linear(in_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.GELU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.GELU(),
            nn.Dropout(self.dropout),
        )

        cont_specs = config.continuous_params
        if cont_specs:
            self.continuous_head: nn.Linear | None = nn.Linear(self.hidden_dim, len(cont_specs))
            cont_low = torch.tensor([p.value_range[0] for p in cont_specs], dtype=torch.float32)
            cont_high = torch.tensor([p.value_range[1] for p in cont_specs], dtype=torch.float32)
        else:
            self.continuous_head = None
            cont_low = torch.empty(0, dtype=torch.float32)
            cont_high = torch.empty(0, dtype=torch.float32)

        self.register_buffer("cont_low", cont_low)
        self.register_buffer("cont_high", cont_high)

        self.categorical_heads = nn.ModuleDict()
        for spec in config.categorical_params:
            assert spec.num_classes is not None
            self.categorical_heads[spec.name] = nn.Linear(self.hidden_dim, spec.num_classes)

    def forward(
        self,
        embedding: torch.Tensor,
        condition: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        if self.condition_dim > 0:
            if condition is None:
                raise ValueError(
                    f"Head expects condition tensor of dim {self.condition_dim}, got None."
                )
            x = torch.cat([embedding, condition], dim=-1)
        else:
            x = embedding

        h = self.trunk(x)

        if self.continuous_head is not None:
            raw_cont = self.continuous_head(h)
            cont_low = self.cont_low.to(dtype=raw_cont.dtype)
            cont_high = self.cont_high.to(dtype=raw_cont.dtype)
            continuous = cont_low + torch.sigmoid(raw_cont) * (cont_high - cont_low)
        else:
            continuous = torch.empty((h.shape[0], 0), device=h.device, dtype=h.dtype)

        categorical = {
            name: head(h) for name, head in self.categorical_heads.items()
        }
        return {
            "continuous": continuous,
            "categorical": categorical,
        }


class InverseSynthModel(nn.Module):
    """End-to-end audio-to-Serum-parameter inverse synthesizer."""

    def __init__(
        self,
        encoder: AudioEncoder,
        head: SerumParamHead,
        config: SynthConfig,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.head = head
        self.config = config

    def forward(
        self,
        audio: torch.Tensor,
        condition: torch.Tensor | None = None,
        is_mel: bool = False,
    ) -> dict[str, Any]:
        embedding = (
            self.encoder.forward_from_mel(audio) if is_mel else self.encoder(audio)
        )
        head_out = self.head(embedding, condition=condition)
        return {
            "continuous": head_out["continuous"],
            "categorical": head_out["categorical"],
            "embedding": embedding,
        }

    @torch.no_grad()
    def predict_params(
        self,
        audio: torch.Tensor | np.ndarray,
        condition: torch.Tensor | None = None,
    ) -> dict[str, float]:
        """Predict normalized `[0.0, 1.0]` VST3 values for every parameter in `config.parameters`."""
        was_training = self.training
        self.eval()
        try:
            device = next(self.parameters()).device
            if isinstance(audio, np.ndarray):
                audio_t = torch.from_numpy(audio).to(device=device, dtype=torch.float32)
            else:
                audio_t = audio.to(device=device, dtype=torch.float32)

            if audio_t.ndim == 1:
                audio_t = audio_t.unsqueeze(0)
            elif audio_t.ndim == 2 and audio_t.shape[0] != 1:
                raise ValueError(
                    f"predict_params expects a single audio clip, got batch size {audio_t.shape[0]}"
                )

            cond_t = (
                condition.to(device=device, dtype=torch.float32)
                if condition is not None
                else None
            )
            if cond_t is not None and cond_t.ndim == 1:
                cond_t = cond_t.unsqueeze(0)

            out = self.forward(audio_t, condition=cond_t)
            cont_vals = out["continuous"][0].detach().cpu().tolist()
            cat_logits = out["categorical"]

            cont_index = {
                spec.name: idx for idx, spec in enumerate(self.config.continuous_params)
            }

            predicted: dict[str, float] = {}
            for spec in self.config.parameters:
                if spec.type == "continuous":
                    predicted[spec.name] = float(cont_vals[cont_index[spec.name]])
                else:
                    logits = cat_logits[spec.name][0]
                    cls_idx = int(logits.argmax(dim=-1).item())
                    predicted[spec.name] = float(spec.class_to_normalized(cls_idx))
            return predicted
        finally:
            if was_training:
                self.train()


class InverseSynthLoss(nn.Module):
    """Config-driven combined MSE (continuous) + Cross-Entropy (categorical) loss.

    Supports:
    - Rebalanced loss weighting (`continuous_weight`, `categorical_weight`).
    - Categorical `label_smoothing` to prevent overconfident logit blowup.
    - Conditional loss masking via `ParamSpec.gated_by` so disabled modules
      (e.g., `osc_b_*` when `osc_b_enable == 0`) do not inject random label noise.
    """

    def __init__(
        self,
        config: SynthConfig,
        continuous_weight: float = 10.0,
        categorical_weight: float = 1.0,
        label_smoothing: float = 0.1,
    ) -> None:
        super().__init__()
        self.config = config
        self.continuous_weight = float(continuous_weight)
        self.categorical_weight = float(categorical_weight)
        self.label_smoothing = float(label_smoothing)

    def _gate_mask(
        self,
        gated_by: str | None,
        targets: dict[str, Any],
        batch_size: int,
        device: torch.device,
    ) -> torch.Tensor:
        if gated_by and gated_by in targets.get("categorical", {}):
            gate = targets["categorical"][gated_by].to(device=device)
            return (gate > 0).to(dtype=torch.float32)
        return torch.ones(batch_size, device=device, dtype=torch.float32)

    def forward(
        self,
        predictions: dict[str, Any],
        targets: dict[str, Any],
    ) -> tuple[torch.Tensor, dict[str, float]]:
        pred_cont: torch.Tensor = predictions["continuous"]
        device = pred_cont.device
        batch_size = int(pred_cont.shape[0])

        cont_specs = self.config.continuous_params
        if cont_specs:
            target_cont = targets["continuous"].to(device=device, dtype=pred_cont.dtype)
            sq_err = (pred_cont - target_cont).pow(2)  # (B, num_cont)
            masks = torch.stack(
                [
                    self._gate_mask(spec.gated_by, targets, batch_size, device)
                    for spec in cont_specs
                ],
                dim=1,
            ).to(dtype=sq_err.dtype)
            denom = masks.sum().clamp_min(1.0)
            cont_loss = (sq_err * masks).sum() / denom
        else:
            cont_loss = torch.zeros((), device=device, dtype=pred_cont.dtype)

        cat_specs = self.config.categorical_params
        if cat_specs:
            cat_losses: list[torch.Tensor] = []
            correct_total = 0
            count_total = 0
            for spec in cat_specs:
                logits = predictions["categorical"][spec.name]
                target_cls = targets["categorical"][spec.name].to(
                    device=device, dtype=torch.long
                )
                per_sample_ce = F.cross_entropy(
                    logits,
                    target_cls,
                    reduction="none",
                    label_smoothing=self.label_smoothing,
                )
                mask = self._gate_mask(spec.gated_by, targets, batch_size, device)
                active = mask.sum()
                if float(active.item()) > 0.0:
                    cat_losses.append((per_sample_ce * mask).sum() / active)
                    with torch.no_grad():
                        preds = logits.argmax(dim=-1)
                        active_bool = mask > 0.5
                        correct_total += int(((preds == target_cls) & active_bool).sum().item())
                        count_total += int(active_bool.sum().item())
            if cat_losses:
                cat_loss = torch.stack(cat_losses).mean()
            else:
                cat_loss = torch.zeros((), device=device, dtype=pred_cont.dtype)
            cat_acc = correct_total / max(count_total, 1)
        else:
            cat_loss = torch.zeros((), device=device, dtype=pred_cont.dtype)
            cat_acc = 1.0

        total_loss = (
            self.continuous_weight * cont_loss + self.categorical_weight * cat_loss
        )
        metrics = {
            "loss": float(total_loss.detach().item()),
            "continuous_mse": float(cont_loss.detach().item()),
            "categorical_ce": float(cat_loss.detach().item()),
            "categorical_acc": float(cat_acc),
        }
        return total_loss, metrics
