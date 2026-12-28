"""Colab-ready training script for the Stage 3 InverseSynthModel."""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, random_split

from src.config import DEFAULT_CONFIG_PATH, EnvSettings, SynthConfig
from src.model.dataset import CachedMelDataset, ShardedSerumDataset, split_shards
from src.model.encoder import AudioEncoder
from src.model.heads import InverseSynthLoss, InverseSynthModel, SerumParamHead


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_arg: str) -> torch.device:
    """Resolve `'auto'`, `'cuda'`, `'cpu'`, or explicit device string."""
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def parse_channels(value: str | Sequence[int]) -> tuple[int, ...]:
    """Parse CNN channel widths from a comma-separated string or integer sequence."""
    if isinstance(value, str):
        parts = [tok.strip() for tok in value.split(",") if tok.strip()]
        channels = tuple(int(tok) for tok in parts)
    else:
        channels = tuple(int(c) for c in value)
    if not channels or any(c <= 0 for c in channels):
        raise ValueError(
            f"channels must be a non-empty sequence of positive integers, got {value!r}"
        )
    return channels


def _detect_split_mode(
    shards_dir: Path,
    train_shards: list[Path],
    val_shards: list[Path],
    has_val_dataset: bool,
) -> str:
    if not val_shards:
        return "random sample split" if has_val_dataset else "no validation split"

    manifest_path = shards_dir / "manifest.json"
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            manifest = None
        if isinstance(manifest, dict):
            raw_train = manifest.get("train_shards")
            raw_val = manifest.get("val_shards")
            if isinstance(raw_train, list) and isinstance(raw_val, list) and raw_train and raw_val:
                m_train = sorted({Path(str(n)).name for n in raw_train})
                m_val = sorted({Path(str(n)).name for n in raw_val})
                if m_train == sorted(p.name for p in train_shards) and m_val == sorted(
                    p.name for p in val_shards
                ):
                    return "preset-disjoint (manifest.json)"

    if all(p.name.startswith("train_") for p in train_shards) and all(
        p.name.startswith("val_") for p in val_shards
    ):
        return "preset-disjoint (train_*/val_* shards)"

    return "random shard split"


def _run_epoch(
    model: InverseSynthModel,
    loader: Iterable[dict[str, Any]],
    criterion: InverseSynthLoss,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.amp.GradScaler | None = None,
    use_amp: bool = False,
    amp_dtype: torch.dtype = torch.float16,
    is_mel: bool = False,
) -> dict[str, float]:
    is_train = optimizer is not None
    model.train(is_train)

    total_samples = 0
    sums = {
        "loss": 0.0,
        "continuous_mse": 0.0,
        "categorical_ce": 0.0,
        "categorical_acc": 0.0,
    }

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for batch in loader:
            raw_audio = batch["audio"]
            if raw_audio.device == device:
                audio = raw_audio.float()
            else:
                is_pinned = raw_audio.is_pinned() if device.type == "cuda" else False
                audio = raw_audio.to(device, non_blocking=is_pinned).float()
            raw_cont = batch["continuous"]
            targets = {
                "continuous": (
                    raw_cont
                    if raw_cont.device == device
                    else raw_cont.to(
                        device, non_blocking=(device.type == "cuda" and raw_cont.is_pinned())
                    )
                ),
                "categorical": {
                    k: (
                        v
                        if v.device == device
                        else v.to(device, non_blocking=(device.type == "cuda" and v.is_pinned()))
                    )
                    for k, v in batch["categorical"].items()
                },
            }
            batch_size = int(audio.shape[0])

            if is_train:
                assert optimizer is not None
                optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(
                device_type=device.type, dtype=amp_dtype, enabled=use_amp
            ):
                preds = model(audio, is_mel=is_mel)
            with torch.amp.autocast(device_type=device.type, enabled=False):
                preds_f32 = {
                    "continuous": preds["continuous"].float(),
                    "categorical": {
                        k: v.float() for k, v in preds["categorical"].items()
                    },
                }
                loss, metrics = criterion(preds_f32, targets)

            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"Non-finite loss detected ({metrics}) | "
                    f"amp_dtype={amp_dtype} | "
                    f"audio_finite={bool(torch.isfinite(audio).all())} "
                    f"audio_range=({float(audio.min()):.2f}, {float(audio.max()):.2f}) | "
                    f"cont_pred_finite={bool(torch.isfinite(preds_f32['continuous']).all())} | "
                    f"cont_targ_finite={bool(torch.isfinite(targets['continuous']).all())}"
                )

            if is_train:
                assert optimizer is not None
                if scaler is not None and use_amp:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                    optimizer.step()

            for key in sums:
                sums[key] += metrics[key] * batch_size
            total_samples += batch_size

    denom = max(total_samples, 1)
    return {k: v / denom for k, v in sums.items()}


def _save_checkpoint(
    path: Path,
    model: InverseSynthModel,
    config: SynthConfig,
    model_kwargs: dict[str, Any],
    epoch: int,
    val_loss: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state_dict": model.state_dict(),
        "config_dict": config.to_dict(),
        "model_kwargs": model_kwargs,
        "epoch": int(epoch),
        "val_loss": float(val_loss),
    }
    torch.save(payload, path)


@torch.no_grad()
def _evaluate_per_param(
    model: InverseSynthModel,
    loader: Iterable[dict[str, Any]],
    config: SynthConfig,
    device: torch.device,
    is_mel: bool = False,
) -> dict[str, dict[str, float]]:
    """Compute masked per-parameter validation MSE (continuous) and accuracy (categorical)."""
    model.eval()
    cont_specs = config.continuous_params
    cat_specs = config.categorical_params

    cont_sq_sum = {p.name: 0.0 for p in cont_specs}
    cont_count = {p.name: 0.0 for p in cont_specs}
    cat_correct = {p.name: 0 for p in cat_specs}
    cat_count = {p.name: 0 for p in cat_specs}

    for batch in loader:
        raw_audio = batch["audio"]
        if raw_audio.device == device:
            audio = raw_audio.float()
        else:
            is_pinned = raw_audio.is_pinned() if device.type == "cuda" else False
            audio = raw_audio.to(device, non_blocking=is_pinned).float()
        preds = model(audio, is_mel=is_mel)
        b = int(audio.shape[0])

        cat_targets = {
            k: (
                v
                if v.device == device
                else v.to(device, non_blocking=(device.type == "cuda" and v.is_pinned()))
            )
            for k, v in batch["categorical"].items()
        }
        targ_c_all = batch["continuous"].to(device=device, dtype=torch.float32) if cont_specs else None
        cont_index = {spec.name: idx for idx, spec in enumerate(cont_specs)}

        if cont_specs and targ_c_all is not None:
            pred_c = preds["continuous"].float()
            sq = (pred_c - targ_c_all).pow(2)
            for idx, spec in enumerate(cont_specs):
                mask = torch.ones(b, device=device, dtype=torch.float32)
                if spec.gated_by and spec.gated_by in cat_targets:
                    mask = mask * (cat_targets[spec.gated_by] > 0).float()
                if spec.active_when is not None:
                    cond_name, cond_thresh = spec.active_when
                    cond_idx = cont_index.get(cond_name)
                    if cond_idx is not None:
                        mask = mask * (targ_c_all[:, cond_idx] > float(cond_thresh)).float()
                cont_sq_sum[spec.name] += float((sq[:, idx] * mask).sum().item())
                cont_count[spec.name] += float(mask.sum().item())

        for spec in cat_specs:
            logits = preds["categorical"][spec.name]
            targ_cls = cat_targets[spec.name]
            pred_cls = logits.argmax(dim=-1)
            mask_b = torch.ones(b, device=device, dtype=torch.bool)
            if spec.gated_by and spec.gated_by in cat_targets:
                mask_b = mask_b & (cat_targets[spec.gated_by] > 0)
            if spec.active_when is not None and targ_c_all is not None:
                cond_name, cond_thresh = spec.active_when
                cond_idx = cont_index.get(cond_name)
                if cond_idx is not None:
                    mask_b = mask_b & (targ_c_all[:, cond_idx] > float(cond_thresh))
            cat_correct[spec.name] += int(((pred_cls == targ_cls) & mask_b).sum().item())
            cat_count[spec.name] += int(mask_b.sum().item())

    return {
        "continuous_mse": {
            name: (cont_sq_sum[name] / max(cont_count[name], 1.0))
            for name in cont_sq_sum
        },
        "categorical_acc": {
            name: (cat_correct[name] / max(cat_count[name], 1))
            for name in cat_correct
        },
    }


def train(
    shards_dir: Path | str,
    config_path: Path | str = DEFAULT_CONFIG_PATH,
    checkpoint_dir: Path | str = Path("checkpoints"),
    epochs: int = 50,
    batch_size: int = 32,
    lr: float = 3e-4,
    weight_decay: float = 1e-2,
    dropout: float = 0.35,
    conv_dropout: float = 0.0,
    continuous_weight: float = 10.0,
    categorical_weight: float = 1.0,
    label_smoothing: float = 0.1,
    spec_augment: bool = True,
    patience: int = 10,
    val_fraction: float = 0.15,
    num_workers: int = 2,
    latent_dim: int = 256,
    seed: int = 42,
    device: str = "auto",
    cache_mels: bool = False,
    cache_mels_device: str = "auto",
    stem_stride: int = 2,
    compile_model: bool = False,
    channels: Sequence[int] | str = (32, 64, 128, 256),
    warmup_epochs: int = 0,
    resume_from: Path | str | None = None,
) -> dict[str, Any]:
    """Train `InverseSynthModel` on sharded FLAC + JSON datasets and save checkpoints."""
    set_seed(seed)
    dev = resolve_device(device)
    resolved_channels = parse_channels(channels)
    use_amp = dev.type == "cuda"
    if use_amp:
        torch.backends.cudnn.benchmark = True
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("high")
    amp_dtype = (
        torch.bfloat16
        if (use_amp and torch.cuda.is_bf16_supported())
        else torch.float16
    )

    config = SynthConfig.from_json(config_path)
    ckpt_dir = Path(checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    train_shards, val_shards = split_shards(
        shards_dir, val_fraction=val_fraction, seed=seed
    )

    train_dataset: Dataset[dict[str, Any]]
    val_dataset: Dataset[dict[str, Any]] | None

    if val_shards:
        train_dataset = ShardedSerumDataset(train_shards, config=config)
        val_dataset = ShardedSerumDataset(val_shards, config=config)
    else:
        full_dataset = ShardedSerumDataset(train_shards, config=config)
        if val_fraction > 0.0 and len(full_dataset) >= 2:
            val_len = max(1, int(round(len(full_dataset) * val_fraction)))
            val_len = min(val_len, len(full_dataset) - 1)
            train_len = len(full_dataset) - val_len
            generator = torch.Generator().manual_seed(seed)
            train_dataset, val_dataset = random_split(
                full_dataset, [train_len, val_len], generator=generator
            )
        else:
            train_dataset = full_dataset
            val_dataset = None

    split_mode = _detect_split_mode(
        Path(shards_dir),
        train_shards=train_shards,
        val_shards=val_shards,
        has_val_dataset=(val_dataset is not None),
    )
    print(
        f"Dataset split [{split_mode}]: "
        f"train_shards={len(train_shards)} val_shards={len(val_shards)}"
    )

    model_kwargs = {
        "sample_rate": config.audio_contract.sample_rate,
        "latent_dim": int(latent_dim),
        "condition_dim": 0,
        "hidden_dim": int(latent_dim),
        "dropout": float(dropout),
        "conv_dropout": float(conv_dropout),
        "stem_stride": int(stem_stride),
        "channels": list(resolved_channels),
    }
    encoder = AudioEncoder(
        sample_rate=model_kwargs["sample_rate"],
        latent_dim=model_kwargs["latent_dim"],
        channels=resolved_channels,
        stem_stride=model_kwargs["stem_stride"],
        spec_augment=bool(spec_augment),
        conv_dropout=model_kwargs["conv_dropout"],
    )
    head = SerumParamHead(
        config=config,
        latent_dim=model_kwargs["latent_dim"],
        condition_dim=model_kwargs["condition_dim"],
        hidden_dim=model_kwargs["hidden_dim"],
        dropout=model_kwargs["dropout"],
    )
    raw_model = InverseSynthModel(encoder=encoder, head=head, config=config).to(dev)
    if resume_from is not None:
        resume_path = Path(resume_from)
        if not resume_path.exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")
        resume_ckpt = torch.load(str(resume_path), map_location=dev, weights_only=False)
        if not isinstance(resume_ckpt, dict) or "model_state_dict" not in resume_ckpt:
            raise ValueError(
                f"Invalid checkpoint format in '{resume_path}': expected a dict containing 'model_state_dict'."
            )
        raw_model.load_state_dict(resume_ckpt["model_state_dict"])
        print(
            f"Loaded initial weights from {resume_path} "
            f"(epoch={resume_ckpt.get('epoch', 'n/a')}, val_loss={resume_ckpt.get('val_loss', 'n/a')})"
        )
    model: Any = raw_model
    if compile_model and dev.type == "cuda" and hasattr(torch, "compile"):
        print("Compiling InverseSynthModel with torch.compile()...")
        model = torch.compile(raw_model)
    criterion = InverseSynthLoss(
        config=config,
        continuous_weight=continuous_weight,
        categorical_weight=categorical_weight,
        label_smoothing=label_smoothing,
    )

    if cache_mels:
        t0 = time.perf_counter()
        cache_batch_size = max(batch_size, 128)
        train_dataset = CachedMelDataset(
            train_dataset,
            encoder=encoder,
            device=dev,
            batch_size=cache_batch_size,
            num_workers=num_workers,
        )
        total_cache_mb = train_dataset.memory_mb
        if val_dataset is not None:
            val_dataset = CachedMelDataset(
                val_dataset,
                encoder=encoder,
                device=dev,
                batch_size=cache_batch_size,
                num_workers=num_workers,
            )
            total_cache_mb += val_dataset.memory_mb
        cache_elapsed = time.perf_counter() - t0
        cache_storage = "CPU RAM"
        if dev.type == "cuda" and cache_mels_device in ("auto", "cuda"):
            cache_bytes = total_cache_mb * 1024.0 * 1024.0
            try:
                free_vram, _total_vram = torch.cuda.mem_get_info(dev)
            except Exception:
                free_vram = 0
            fits_vram = free_vram >= max(cache_bytes * 3.0, cache_bytes + 2.0 * (1024.0 ** 3))
            if cache_mels_device == "cuda" or fits_vram:
                train_dataset.to(dev)
                if isinstance(val_dataset, CachedMelDataset):
                    val_dataset.to(dev)
                cache_storage = "GPU VRAM"
        print(
            f"Cached Log-Mel spectrograms in {cache_storage}: {total_cache_mb:.1f} MB "
            f"in {cache_elapsed:.1f}s"
        )
        loader_workers = 0
        persistent_workers = False
    else:
        loader_workers = num_workers
        persistent_workers = num_workers > 0

    pin_memory = dev.type == "cuda"
    train_loader: DataLoader[dict[str, Any]] | None = None
    val_loader: DataLoader[dict[str, Any]] | None = None
    if not isinstance(train_dataset, CachedMelDataset):
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=loader_workers,
            pin_memory=pin_memory,
            persistent_workers=persistent_workers,
            drop_last=False,
        )
    if val_dataset is not None and not isinstance(val_dataset, CachedMelDataset):
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=loader_workers,
            pin_memory=pin_memory,
            persistent_workers=persistent_workers,
            drop_last=False,
        )

    try:
        optimizer = torch.optim.AdamW(
            raw_model.parameters(),
            lr=lr,
            weight_decay=weight_decay,
            fused=(dev.type == "cuda"),
        )
    except TypeError:
        optimizer = torch.optim.AdamW(
            raw_model.parameters(), lr=lr, weight_decay=weight_decay
        )

    effective_warmup = min(max(int(warmup_epochs), 0), max(int(epochs) - 1, 0))
    if effective_warmup > 0:
        warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
            optimizer,
            start_factor=0.1,
            end_factor=1.0,
            total_iters=effective_warmup,
        )
        cosine_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(epochs - effective_warmup, 1),
        )
        scheduler: Any = torch.optim.lr_scheduler.SequentialLR(
            optimizer,
            schedulers=[warmup_scheduler, cosine_scheduler],
            milestones=[effective_warmup],
        )
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(epochs, 1)
        )

    use_grad_scaler = use_amp and amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_grad_scaler) if use_grad_scaler else None

    best_val_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    best_path = ckpt_dir / "best.pt"
    last_path = ckpt_dir / "last.pt"
    history: list[dict[str, Any]] = []
    gen_device = (
        train_dataset.storage_device
        if isinstance(train_dataset, CachedMelDataset)
        else torch.device("cpu")
    )
    batch_gen = torch.Generator(device=gen_device).manual_seed(seed)

    print(
        f"Training InverseSynthModel on {dev} | "
        f"train_samples={len(train_dataset)} "
        f"val_samples={len(val_dataset) if val_dataset is not None else 0} | "
        f"continuous={config.num_continuous} categorical={config.num_categorical} | "
        f"channels={list(resolved_channels)} warmup={effective_warmup} | "
        f"w_cont={continuous_weight:g} w_cat={categorical_weight:g} "
        f"ls={label_smoothing:g} drop={dropout:g} conv_drop={conv_dropout:g} "
        f"wd={weight_decay:g} spec_aug={spec_augment} patience={patience}"
    )

    for epoch in range(1, epochs + 1):
        t_ep = time.perf_counter()
        if isinstance(train_dataset, CachedMelDataset):
            train_batches: Iterable[dict[str, Any]] = train_dataset.iter_batches(
                batch_size=batch_size, shuffle=True, generator=batch_gen
            )
        else:
            assert train_loader is not None
            train_batches = train_loader

        train_metrics = _run_epoch(
            model=model,
            loader=train_batches,
            criterion=criterion,
            device=dev,
            optimizer=optimizer,
            scaler=scaler,
            use_amp=use_amp,
            amp_dtype=amp_dtype,
            is_mel=cache_mels,
        )
        if val_dataset is not None:
            if isinstance(val_dataset, CachedMelDataset):
                val_batches: Iterable[dict[str, Any]] = val_dataset.iter_batches(
                    batch_size=batch_size, shuffle=False
                )
            else:
                assert val_loader is not None
                val_batches = val_loader
            val_metrics = _run_epoch(
                model=model,
                loader=val_batches,
                criterion=criterion,
                device=dev,
                optimizer=None,
                scaler=None,
                use_amp=use_amp,
                amp_dtype=amp_dtype,
                is_mel=cache_mels,
            )
            monitor_loss = val_metrics["loss"]
        else:
            val_metrics = train_metrics
            monitor_loss = train_metrics["loss"]

        current_lr = float(optimizer.param_groups[0]["lr"])
        scheduler.step()

        record = {
            "epoch": epoch,
            "lr": current_lr,
            "train": train_metrics,
            "val": val_metrics,
        }
        history.append(record)

        ep_sec = time.perf_counter() - t_ep
        print(
            f"Epoch {epoch:03d}/{epochs:03d} ({ep_sec:.1f}s) | lr={current_lr:.2e} | "
            f"train_loss={train_metrics['loss']:.4f} "
            f"(mse={train_metrics['continuous_mse']:.4f}, ce={train_metrics['categorical_ce']:.4f}, "
            f"acc={train_metrics['categorical_acc']:.3f}) | "
            f"val_loss={val_metrics['loss']:.4f} "
            f"(mse={val_metrics['continuous_mse']:.4f}, ce={val_metrics['categorical_ce']:.4f}, "
            f"acc={val_metrics['categorical_acc']:.3f})"
        )

        _save_checkpoint(
            path=last_path,
            model=raw_model,
            config=config,
            model_kwargs=model_kwargs,
            epoch=epoch,
            val_loss=monitor_loss,
        )
        if monitor_loss < best_val_loss:
            best_val_loss = monitor_loss
            best_epoch = epoch
            epochs_without_improvement = 0
            _save_checkpoint(
                path=best_path,
                model=raw_model,
                config=config,
                model_kwargs=model_kwargs,
                epoch=epoch,
                val_loss=monitor_loss,
            )
        else:
            epochs_without_improvement += 1
            if patience > 0 and epochs_without_improvement >= patience:
                print(
                    f"Early stopping at epoch {epoch:03d} "
                    f"(no val_loss improvement for {patience} epochs; best was epoch {best_epoch:03d} "
                    f"with val_loss={best_val_loss:.4f})."
                )
                break

    per_param_metrics: dict[str, dict[str, float]] = {}
    eval_dataset = val_dataset if val_dataset is not None else train_dataset
    if isinstance(eval_dataset, CachedMelDataset):
        eval_batches: Iterable[dict[str, Any]] = eval_dataset.iter_batches(
            batch_size=batch_size, shuffle=False
        )
    else:
        eval_loader = val_loader if val_loader is not None else train_loader
        assert eval_loader is not None
        eval_batches = eval_loader
    if best_path.exists():
        best_ckpt = torch.load(str(best_path), map_location=dev, weights_only=False)
        raw_model.load_state_dict(best_ckpt["model_state_dict"])
    per_param_metrics = _evaluate_per_param(
        model=raw_model,
        loader=eval_batches,
        config=config,
        device=dev,
        is_mel=cache_mels,
    )
    print(f"\nBest checkpoint (epoch {best_epoch:03d}) per-parameter validation summary:")
    for name, mse in sorted(per_param_metrics["continuous_mse"].items(), key=lambda kv: kv[1]):
        print(f"  [cont] {name:<24s} mse={mse:.4f}")
    for name, acc in sorted(per_param_metrics["categorical_acc"].items(), key=lambda kv: -kv[1]):
        print(f"  [cat ] {name:<24s} acc={acc:.3f}")

    history_path = ckpt_dir / "training_history.json"
    history_payload = {
        "best_epoch": int(best_epoch),
        "best_val_loss": float(best_val_loss),
        "config_instrument": config.instrument,
        "model_kwargs": model_kwargs,
        "split_mode": split_mode,
        "train_shards": [p.name for p in train_shards],
        "val_shards": [p.name for p in val_shards],
        "history": history,
        "per_param_metrics": per_param_metrics,
    }
    history_path.write_text(json.dumps(history_payload, indent=2), encoding="utf-8")

    return {
        "best_val_loss": best_val_loss,
        "best_epoch": best_epoch,
        "best_checkpoint": best_path,
        "last_checkpoint": last_path,
        "history_path": history_path,
        "history": history,
        "per_param_metrics": per_param_metrics,
    }


def main(argv: list[str] | None = None) -> int:
    env = EnvSettings.from_env()
    parser = argparse.ArgumentParser(
        description="Train the Stage 3 InverseSynthModel on sharded Serum 2 datasets."
    )
    parser.add_argument("--shards-dir", type=Path, default=env.dataset_output_dir)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--checkpoint-dir", type=Path, default=env.checkpoint_dir)
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--dropout", type=float, default=0.35)
    parser.add_argument(
        "--conv-dropout",
        type=float,
        default=0.15,
        help="2D spatial dropout after CNN stages to curb preset memorization (default: 0.15).",
    )
    parser.add_argument("--continuous-weight", type=float, default=10.0)
    parser.add_argument("--categorical-weight", type=float, default=1.0)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--no-spec-augment", action="store_true")
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--latent-dim", type=int, default=256)
    parser.add_argument(
        "--channels",
        type=str,
        default="32,64,128,256",
        help="Comma-separated AudioEncoder CNN stage channel widths (e.g. '32,64,128,256' or '48,96,192,384').",
    )
    parser.add_argument(
        "--warmup-epochs",
        type=int,
        default=3,
        help="Linear LR warmup epochs before cosine decay (default: 3).",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Optional `.pt` checkpoint path to initialize model weights from before training.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument(
        "--cache-mels",
        action="store_true",
        help="Precompute and cache Log-Mel spectrograms before training (auto-stored in GPU VRAM if headroom allows).",
    )
    parser.add_argument(
        "--cache-mels-device",
        choices=["auto", "cuda", "cpu"],
        default="auto",
        help="Where to store cached Log-Mel tensors when --cache-mels is set (default: auto).",
    )
    parser.add_argument(
        "--stem-stride",
        type=int,
        default=2,
        help="Stride for initial AudioEncoder stem Conv2d (default: 2 for ~3x faster training).",
    )
    parser.add_argument(
        "--compile",
        action="store_true",
        help="Enable torch.compile() on CUDA GPUs for fused Conv+BN+GELU kernels.",
    )
    args = parser.parse_args(argv)

    result = train(
        shards_dir=args.shards_dir,
        config_path=args.config,
        checkpoint_dir=args.checkpoint_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        dropout=args.dropout,
        conv_dropout=args.conv_dropout,
        continuous_weight=args.continuous_weight,
        categorical_weight=args.categorical_weight,
        label_smoothing=args.label_smoothing,
        spec_augment=not args.no_spec_augment,
        patience=args.patience,
        val_fraction=args.val_fraction,
        num_workers=args.num_workers,
        latent_dim=args.latent_dim,
        seed=args.seed,
        device=args.device,
        cache_mels=args.cache_mels,
        cache_mels_device=args.cache_mels_device,
        stem_stride=args.stem_stride,
        compile_model=args.compile,
        channels=parse_channels(args.channels),
        warmup_epochs=args.warmup_epochs,
        resume_from=args.resume,
    )
    print(
        f"Training complete. Best val_loss={result['best_val_loss']:.4f} | "
        f"best={result['best_checkpoint']} | last={result['last_checkpoint']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
