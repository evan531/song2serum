"""Pure PyTorch Log-Mel Spectrogram + Residual 2D CNN Audio Encoder."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
import torch.nn as nn


def _hz_to_mel(hz: np.ndarray) -> np.ndarray:
    """Convert frequency in Hz to HTK Mel scale."""
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
    """Convert HTK Mel scale back to Hz."""
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def build_mel_filterbank(
    sample_rate: int,
    n_fft: int,
    n_mels: int,
    f_min: float = 20.0,
    f_max: float | None = None,
) -> torch.Tensor:
    """Build a Slaney-normalized triangular Mel filterbank matrix `(n_mels, n_fft // 2 + 1)`."""
    nyquist = sample_rate / 2.0
    upper = nyquist if f_max is None else min(float(f_max), nyquist)
    lower = max(0.0, float(f_min))
    if lower >= upper:
        raise ValueError(f"f_min ({lower}) must be less than f_max ({upper}).")

    n_freqs = n_fft // 2 + 1
    fft_freqs = np.linspace(0.0, nyquist, n_freqs, dtype=np.float64)

    mel_min = _hz_to_mel(np.array([lower], dtype=np.float64))[0]
    mel_max = _hz_to_mel(np.array([upper], dtype=np.float64))[0]
    mel_points = np.linspace(mel_min, mel_max, n_mels + 2, dtype=np.float64)
    hz_points = _mel_to_hz(mel_points)

    fb = np.zeros((n_mels, n_freqs), dtype=np.float64)
    for m in range(n_mels):
        f_left, f_center, f_right = hz_points[m], hz_points[m + 1], hz_points[m + 2]
        left_slope = (fft_freqs - f_left) / max(f_center - f_left, 1e-12)
        right_slope = (f_right - fft_freqs) / max(f_right - f_center, 1e-12)
        fb[m] = np.maximum(0.0, np.minimum(left_slope, right_slope))

        # Slaney-style area normalization so filter energy is balanced across frequency bands
        enorm = 2.0 / max(f_right - f_left, 1e-12)
        fb[m] *= enorm

    return torch.from_numpy(fb.astype(np.float32))


class ResidualBlock2d(nn.Module):
    """2D convolutional residual block with BatchNorm and GELU."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.act = nn.GELU()
        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
        self.bn2 = nn.BatchNorm2d(out_channels)

        if stride != 1 or in_channels != out_channels:
            self.shortcut: nn.Module = nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.shortcut(x)
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.act(out + residual)


class AudioEncoder(nn.Module):
    """Pure PyTorch Log-Mel Spectrogram + multi-stage 2D Residual CNN encoder.

    Produces a fixed-size latent embedding `(B, latent_dim)` from raw mono waveforms
    without requiring `torchaudio`. Supports `freeze()` / `unfreeze()` for V2 head
    swapping and instrument conditioning.
    """

    def __init__(
        self,
        sample_rate: int = 44100,
        n_fft: int = 2048,
        hop_length: int = 512,
        win_length: int | None = None,
        n_mels: int = 128,
        f_min: float = 20.0,
        f_max: float | None = None,
        latent_dim: int = 256,
        channels: Sequence[int] = (32, 64, 128, 256),
        stem_stride: int = 2,
        log_eps: float = 1e-6,
        spec_augment: bool = False,
        freq_mask_param: int = 16,
        time_mask_param: int = 24,
        num_freq_masks: int = 2,
        num_time_masks: int = 2,
        mel_noise_std: float = 0.05,
        mel_tilt_std: float = 0.15,
        conv_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if not channels:
            raise ValueError("channels must contain at least one stage width.")

        self.sample_rate = int(sample_rate)
        self.n_fft = int(n_fft)
        self.hop_length = int(hop_length)
        self.win_length = int(win_length if win_length is not None else n_fft)
        self.n_mels = int(n_mels)
        self.f_min = float(f_min)
        self.f_max = float(sample_rate / 2.0 if f_max is None else f_max)
        self.latent_dim = int(latent_dim)
        self.stem_stride = int(stem_stride)
        self.log_eps = float(log_eps)
        self.spec_augment = bool(spec_augment)
        self.freq_mask_param = int(freq_mask_param)
        self.time_mask_param = int(time_mask_param)
        self.num_freq_masks = int(num_freq_masks)
        self.num_time_masks = int(num_time_masks)
        self.mel_noise_std = float(mel_noise_std)
        self.mel_tilt_std = float(mel_tilt_std)
        self.conv_dropout = float(conv_dropout)
        self._frozen = False

        # Pure PyTorch buffers so `.to(device)` moves front-end automatically
        self.register_buffer("window", torch.hann_window(self.win_length))
        self.register_buffer(
            "mel_basis",
            build_mel_filterbank(
                sample_rate=self.sample_rate,
                n_fft=self.n_fft,
                n_mels=self.n_mels,
                f_min=self.f_min,
                f_max=self.f_max,
            ),
        )

        self.input_norm = nn.BatchNorm2d(1)
        self.stem = nn.Sequential(
            nn.Conv2d(1, channels[0], kernel_size=3, stride=self.stem_stride, padding=1, bias=False),
            nn.BatchNorm2d(channels[0]),
            nn.GELU(),
        )

        stages: list[nn.Module] = []
        in_ch = channels[0]
        for stage_idx, out_ch in enumerate(channels):
            stride = 1 if stage_idx == 0 else 2
            stages.append(ResidualBlock2d(in_ch, out_ch, stride=stride))
            stages.append(ResidualBlock2d(out_ch, out_ch, stride=1))
            in_ch = out_ch
        self.stages = nn.Sequential(*stages)
        self.stage_drop: nn.Module = (
            nn.Dropout2d(p=self.conv_dropout) if self.conv_dropout > 0.0 else nn.Identity()
        )

        self.proj = nn.Sequential(
            nn.Linear(in_ch * 2, self.latent_dim),
            nn.LayerNorm(self.latent_dim),
        )

    def compute_log_mel(self, audio: torch.Tensor) -> torch.Tensor:
        """Compute Log-Mel spectrogram `(B, 1, n_mels, T_frames)` from `(B, T)` waveform."""
        if audio.ndim == 3 and audio.shape[1] == 1:
            audio = audio.squeeze(1)
        elif audio.ndim == 1:
            audio = audio.unsqueeze(0)
        elif audio.ndim != 2:
            raise ValueError(
                f"Expected audio tensor of shape (B, T), (B, 1, T), or (T,), got {tuple(audio.shape)}"
            )

        # Compute STFT, power spectrum, and Mel projection strictly in float32.
        # Under CUDA float16 AMP, `torch.matmul` otherwise downcasts `power_spec`
        # (>65504 for loud bass fundamentals) to float16 -> Inf -> 0*Inf = NaN.
        orig_dtype = audio.dtype
        with torch.amp.autocast(device_type=audio.device.type, enabled=False):
            audio_f32 = audio.float()
            window = self.window.to(dtype=torch.float32)
            mel_basis = self.mel_basis.to(dtype=torch.float32)

            stft = torch.stft(
                audio_f32,
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                win_length=self.win_length,
                window=window,
                center=True,
                return_complex=True,
            )
            power_spec = stft.real.pow(2) + stft.imag.pow(2)  # (B, n_freqs, T_frames)
            mel_spec = torch.matmul(mel_basis, power_spec)  # (B, n_mels, T_frames)
            log_mel = torch.log(mel_spec.clamp_min(self.log_eps))
        return log_mel.unsqueeze(1).to(dtype=orig_dtype)

    def freeze(self) -> None:
        """Freeze encoder weights and BatchNorm statistics for V2 head fine-tuning."""
        self._frozen = True
        for param in self.parameters():
            param.requires_grad = False
        super().train(False)

    def unfreeze(self) -> None:
        """Unfreeze encoder weights for end-to-end training."""
        self._frozen = False
        for param in self.parameters():
            param.requires_grad = True

    def train(self, mode: bool = True) -> "AudioEncoder":
        if self._frozen:
            return super().train(False)
        return super().train(mode)

    def _apply_spec_augment(self, norm_mel: torch.Tensor) -> torch.Tensor:
        """Apply vectorized per-sample SpecAugment + spectral tilt/gain jitter on standardized Mel.

        Runs *after* `self.input_norm` so masking with `0.0` fills with the exact standardized
        mean (avoiding fake loud spikes or BatchNorm train/eval running-stat drift) and uses
        pure tensor ops with zero Python RNG calls so `torch.compile()` stays graph-break-free.
        """
        x = norm_mel
        b, _c, n_mels, n_frames = x.shape

        if self.mel_tilt_std > 0.0:
            gain = (
                torch.rand((b, 1, 1, 1), device=x.device, dtype=x.dtype) * 2.0 - 1.0
            ) * self.mel_tilt_std
            slope = (
                torch.rand((b, 1, 1, 1), device=x.device, dtype=x.dtype) * 2.0 - 1.0
            ) * self.mel_tilt_std
            freq_ramp = torch.linspace(
                -1.0, 1.0, n_mels, device=x.device, dtype=x.dtype
            ).view(1, 1, n_mels, 1)
            x = x + gain + slope * freq_ramp

        if self.mel_noise_std > 0.0:
            x = x + torch.randn_like(x) * self.mel_noise_std

        if self.freq_mask_param > 0 and self.num_freq_masks > 0 and n_mels > 1:
            max_f = min(self.freq_mask_param, n_mels - 1)
            f_idx = torch.arange(n_mels, device=x.device).view(1, 1, n_mels, 1)
            for _ in range(self.num_freq_masks):
                widths = torch.randint(0, max_f + 1, (b, 1, 1, 1), device=x.device)
                starts = (
                    torch.rand((b, 1, 1, 1), device=x.device)
                    * (n_mels - widths).clamp_min(1)
                ).long()
                mask = (f_idx >= starts) & (f_idx < starts + widths)
                x = x.masked_fill(mask, 0.0)

        if self.time_mask_param > 0 and self.num_time_masks > 0 and n_frames > 1:
            max_t = min(self.time_mask_param, n_frames - 1)
            t_idx = torch.arange(n_frames, device=x.device).view(1, 1, 1, n_frames)
            for _ in range(self.num_time_masks):
                widths = torch.randint(0, max_t + 1, (b, 1, 1, 1), device=x.device)
                starts = (
                    torch.rand((b, 1, 1, 1), device=x.device)
                    * (n_frames - widths).clamp_min(1)
                ).long()
                mask = (t_idx >= starts) & (t_idx < starts + widths)
                x = x.masked_fill(mask, 0.0)

        return x

    def forward_from_mel(self, log_mel: torch.Tensor) -> torch.Tensor:
        """Encode a precomputed `(B, 1, n_mels, T_frames)` Log-Mel tensor into `(B, latent_dim)`."""
        x = self.input_norm(log_mel)
        if self.training and self.spec_augment:
            x = self._apply_spec_augment(x)
        x = self.stem(x)
        x = self.stages(x)
        x = self.stage_drop(x)

        avg_pool = x.mean(dim=(-2, -1))
        max_pool = x.amax(dim=(-2, -1))
        pooled = torch.cat([avg_pool, max_pool], dim=-1)
        return self.proj(pooled)

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        return self.forward_from_mel(self.compute_log_mel(audio))
