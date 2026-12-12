"""a009 的"论文对齐版" UFP（Alg.1/2/3）——不改上游 third_party/Enkidu，只在 adapter 层启用。

与上游实现的 5 处差异，在这里逐条对齐（`--align paper` 或 `E2E_A009_ALIGN=paper`）：

1. **δ 初始化**：论文 `U(0,1)`；上游 `randn`
2. **TemporalAugmentation**：随机时间偏移（+可选帧掩蔽）；上游是死代码、`random_offset=False`
3. **损失**：论文 `L = Lfea + λ·Lper`（Lfea 最小化）；上游 `1 − MSE`
4. **范数约束**：论文 `‖δ‖ ≤ ε`（这里按 L∞ 投影）；上游无
5. **平滑**：论文 `FreqSmoother`（对 δ 做 k=5 滑动平均）；上游对整个加噪谱做 Wiener

注意：ε 的确切范数形式论文没给公式细节，本实现取 L∞（逐元素截断），并在 meta 里记录。
"""
from __future__ import annotations

import random

import torch
import torch.nn.functional as F


def freq_smooth(delta: torch.Tensor, k: int = 5) -> torch.Tensor:
    """沿时间维做 k 点滑动平均（论文 Alg.2 的 FreqSmoother）。delta: [1, F, L]。"""
    if k <= 1:
        return delta
    d = delta.reshape(-1, 1, delta.shape[-1])
    pad = k // 2
    d = F.pad(d, (pad, pad), mode="replicate")
    w = torch.ones(1, 1, k, device=delta.device, dtype=delta.dtype) / k
    return F.conv1d(d, w).reshape(delta.shape)


def tile(delta: torch.Tensor, frames: int, offset: int = 0) -> torch.Tensor:
    """满帧平铺（论文 Eq.10 的 `δ[:, m mod L]`），尾部余数帧也覆盖。"""
    L = delta.shape[-1]
    idx = (torch.arange(frames, device=delta.device) + offset) % L
    return delta[..., idx]


def add_noise_paper(enkidu, waveform, d_r: torch.Tensor, d_i: torch.Tensor,
                    level: float | None = None, random_offset: bool = True) -> torch.Tensor:
    """按论文的 Tiler 把 δ 平铺到整段频谱，再 iSTFT 回波形。"""
    x = waveform.reshape(1, -1).to(enkidu.device)
    stft = torch.stft(x, n_fft=enkidu.n_fft, hop_length=enkidu.hop_length,
                      win_length=enkidu.win_length, return_complex=True,
                      window=enkidu.window)
    frames = stft.shape[-1]
    off = random.randint(0, d_r.shape[-1] - 1) if random_offset else 0
    r = tile(freq_smooth(d_r), frames, off)[..., :frames]
    i = tile(freq_smooth(d_i), frames, off)[..., :frames]
    lvl = enkidu.noise_level if level is None else level
    out = torch.complex(stft.real + r * lvl, stft.imag + i * lvl)
    y = torch.istft(out, n_fft=enkidu.n_fft, hop_length=enkidu.hop_length,
                    win_length=enkidu.win_length, window=enkidu.window,
                    length=x.shape[-1])
    return y.reshape(1, -1).clamp(-1.0, 1.0).to(waveform.device)


def train_paper(enkidu, audios, lambda_perceptual: float = 0.1,
                eps: float | None = None, quiet: bool = True) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """论文 Alg.1：δ~U(0,1)，Adam，L = Lfea + λLper，逐步投影 ‖δ‖∞≤ε。"""
    from third_party.Enkidu.core.enkidu import Enkidu

    F_bins = enkidu.n_fft // 2 + 1
    L = enkidu.frame_length
    d_r = torch.rand((1, F_bins, L), device=enkidu.device, requires_grad=True)
    d_i = torch.rand((1, F_bins, L), device=enkidu.device, requires_grad=True)
    opt = torch.optim.Adam([d_r, d_i], lr=enkidu.alpha, weight_decay=enkidu.decay)

    for step in range(enkidu.steps):
        opt.zero_grad()
        total = 0.0
        for x in audios:
            y = add_noise_paper(enkidu, x, d_r, d_i)
            e = Enkidu.extract_embedding(x, enkidu.model, enkidu.device)
            eh = Enkidu.extract_embedding(y, enkidu.model, enkidu.device)
            lfea = ((e - eh) ** 2).mean()
            lper = Enkidu.perceptual_loss(x.reshape(1, -1).to(enkidu.device), y)
            total = total + lfea + lambda_perceptual * lper
        total.backward()
        opt.step()
        if eps is not None:
            with torch.no_grad():
                d_r.clamp_(-eps, eps)
                d_i.clamp_(-eps, eps)
        if not quiet and (step + 1) % 10 == 0:
            print(f"[paper] step {step + 1}/{enkidu.steps} loss={float(total):.4f}")

    meta = {
        "align": "paper",
        "init": "uniform(0,1)",
        "loss": "lfea + lambda*lper",
        "smoother": "freq_smooth(k=5)",
        "tiling": "full-frame mod",
        "temporal_aug": True,
        "eps": eps,
        "delta_absmax": round(float(max(d_r.abs().max(), d_i.abs().max())), 4),
    }
    return d_r.detach(), d_i.detach(), meta
