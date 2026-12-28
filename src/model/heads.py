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
    - Rebalanced loss weighting (`continuous_weight`, `categorical_weight`, per-param `loss_weight`).
    - Categorical `label_smoothing` to prevent overconfident logit blowup.
    - Conditional loss masking via `ParamSpec.gated_by` (categorical gate > 0) and
      `ParamSpec.active_when` (continuous target > threshold) so disabled or inaudible
      modules (e.g., `osc_b_*` when `osc_b_enable == 0`, `osc_a_warp_mode` when
      `osc_a_warp_val <= 0.05`, `filter_*` when `filter_mix <= 0.08`) do not inject noise.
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
        self._cont_index: dict[str, int] = {
            spec.name: idx for idx, spec in enumerate(config.continuous_params)
        }
        cont_w = (
            torch.tensor([float(spec.loss_weight) for spec in config.continuous_params], dtype=torch.float32)
            if config.continuous_params
            else torch.empty(0, dtype=torch.float32)
        )
        self.register_buffer("_cont_loss_weights", cont_w)

    def _param_active_mask(
        self,
        gated_by: str | None,
        active_when: tuple[str, float] | None,
        targets: dict[str, Any],
        batch_size: int,
        device: torch.device,
    ) -> torch.Tensor:
        mask = torch.ones(batch_size, device=device, dtype=torch.float32)
        if gated_by and gated_by in targets.get("categorical", {}):
            gate = targets["categorical"][gated_by].to(device=device)
            mask = mask * (gate > 0).to(dtype=torch.float32)
        if active_when is not None:
            cond_name, cond_thresh = active_when
            cond_idx = self._cont_index.get(cond_name)
            target_cont = targets.get("continuous")
            if cond_idx is not None and isinstance(target_cont, torch.Tensor) and target_cont.ndim == 2:
                cond_vals = target_cont[:, cond_idx].to(device=device, dtype=torch.float32)
                mask = mask * (cond_vals > float(cond_thresh)).to(dtype=torch.float32)
        return mask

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
                    self._param_active_mask(
                        spec.gated_by, spec.active_when, targets, batch_size, device
                    )
                    for spec in cont_specs
                ],
                dim=1,
            ).to(dtype=sq_err.dtype)
            weights = self._cont_loss_weights.to(device=device, dtype=sq_err.dtype).unsqueeze(0)
            weighted_masks = masks * weights
            denom = weighted_masks.sum().clamp_min(1.0)
            cont_loss = (sq_err * weighted_masks).sum() / denom
            unweighted_mse = (sq_err * masks).sum() / masks.sum().clamp_min(1.0)
        else:
            cont_loss = torch.zeros((), device=device, dtype=pred_cont.dtype)
            unweighted_mse = cont_loss

        cat_specs = self.config.categorical_params
        if cat_specs:
            cat_weighted_sum = torch.zeros((), device=device, dtype=pred_cont.dtype)
            cat_weight_total = torch.zeros((), device=device, dtype=pred_cont.dtype)
            correct_total = torch.zeros((), device=device, dtype=torch.long)
            count_total = torch.zeros((), device=device, dtype=torch.long)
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
                mask = self._param_active_mask(
                    spec.gated_by, spec.active_when, targets, batch_size, device
                )
                active = mask.sum()
                has_active = (active > 0).to(dtype=pred_cont.dtype)
                w = float(spec.loss_weight)
                cat_weighted_sum = cat_weighted_sum + has_active * w * (
                    (per_sample_ce * mask).sum() / active.clamp_min(1.0)
                )
                cat_weight_total = cat_weight_total + has_active * w
                with torch.no_grad():
                    preds = logits.argmax(dim=-1)
                    active_bool = mask > 0.5
                    correct_total = correct_total + ((preds == target_cls) & active_bool).sum()
                    count_total = count_total + active_bool.sum()
            cat_loss = torch.where(
                cat_weight_total > 0,
                cat_weighted_sum / cat_weight_total.clamp_min(1e-8),
                torch.zeros((), device=device, dtype=pred_cont.dtype),
            )
            cat_acc = float(
                (correct_total.float() / count_total.clamp_min(1).float()).detach().item()
            )
        else:
            cat_loss = torch.zeros((), device=device, dtype=pred_cont.dtype)
            cat_acc = 1.0

        total_loss = (
            self.continuous_weight * cont_loss + self.categorical_weight * cat_loss
        )
        metrics = {
            "loss": float(total_loss.detach().item()),
            "continuous_mse": float(unweighted_mse.detach().item()),
            "categorical_ce": float(cat_loss.detach().item()),
            "categorical_acc": float(cat_acc),
        }
        return total_loss, metrics
