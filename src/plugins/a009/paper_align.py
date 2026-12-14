"""a009 的"论文对齐版" UFP（Alg.1/2/3）——不改上游 third_party/Enkidu，只在 adapter 层启用。

严格对照论文 Alg.1 / Alg.2 / Eq.3 与上游 `enkidu.py`：
1. **δ 初始化**：论文 Alg.1 为 `N(0, 1)`；
2. **Tiler（Alg.2）**：先对 `(δ_r, δ_i)` 做 `FreqSmoother(k=5)`，训练时启用随机时间偏移与帧掩蔽
   `mask_ratio=0.3`，部署时满帧平铺（`mask_ratio=0.0, random_offset=False`，覆盖尾部余数帧）；
3. **损失（Eq.3）**：`L = L_fea(E(x), E(x̃)) + λ·L_per(x, x̃)`，其中破坏特征损失
   `L_fea = 1 - MSE(E(x), E(x̃))`（与上游 `enkidu.py:267` 一致：最小化 L 即**最大化**声纹 L2 距离）；
4. **范数约束**：可选 `‖δ‖∞ ≤ ε` 逐步投影；
5. **工程优化**：预计算干净样本 `E(x)`（省 50% 计算），逐条 `(loss / N).backward()` 累加梯度
   （与 Alg.1 `∇ ← ∇ + ∇L` 数学等价，避免 70 张反传图同时常驻内存导致 15 GB OOM）。
"""
from __future__ import annotations

import random
import time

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
                    level: float | None = None, random_offset: bool = True,
                    mask_ratio: float = 0.0) -> torch.Tensor:
    """按论文 Alg.2 Tiler 把平滑后的 δ 平铺到整段频谱，再 iSTFT 回波形。"""
    x = waveform.reshape(1, -1).to(enkidu.device)
    stft = torch.stft(x, n_fft=enkidu.n_fft, hop_length=enkidu.hop_length,
                      win_length=enkidu.win_length, return_complex=True,
                      window=enkidu.window)
    frames = stft.shape[-1]
    L = d_r.shape[-1]
    off = random.randint(0, L - 1) if random_offset else 0
    r = tile(freq_smooth(d_r), frames, off)[..., :frames]
    i = tile(freq_smooth(d_i), frames, off)[..., :frames]
    if mask_ratio > 0.0 and frames > 1:
        n_blocks = max(1, (frames + L - 1) // L)
        keep = (torch.rand(n_blocks, device=enkidu.device) >= mask_ratio)
        if not keep.any():
            keep[random.randint(0, n_blocks - 1)] = True
        mask = keep.repeat_interleave(L)[:frames].to(r.dtype).view(1, 1, frames)
        r = r * mask
        i = i * mask
    lvl = enkidu.noise_level if level is None else level
    out = torch.complex(stft.real + r * lvl, stft.imag + i * lvl)
    y = torch.istft(out, n_fft=enkidu.n_fft, hop_length=enkidu.hop_length,
                    win_length=enkidu.win_length, window=enkidu.window,
                    length=x.shape[-1])
    return y.reshape(1, -1).clamp(-1.0, 1.0).to(waveform.device)


def train_paper(enkidu, audios, lambda_perceptual: float = 0.1,
                eps: float | None = None, quiet: bool = True) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """论文 Alg.1：δ~N(0,1)，Adam，L = (1 - MSE(E(x), E(x̃))) + λ·L_per，逐条累积梯度。"""
    from third_party.Enkidu.core.enkidu import Enkidu

    F_bins = enkidu.n_fft // 2 + 1
    L = enkidu.frame_length
    d_r = torch.randn((1, F_bins, L), device=enkidu.device, requires_grad=True)
    d_i = torch.randn((1, F_bins, L), device=enkidu.device, requires_grad=True)
    if eps is not None:
        with torch.no_grad():
            d_r.clamp_(-eps, eps)
            d_i.clamp_(-eps, eps)
    opt = torch.optim.Adam([d_r, d_i], lr=enkidu.alpha, weight_decay=enkidu.decay)

    # 预计算所有干净音频的 embedding（常量，无需每步重算，省一半 CPU 时间）
    audios_dev = [x.reshape(1, -1).to(enkidu.device) for x in audios]
    with torch.no_grad():
        clean_embs = [Enkidu.extract_embedding(x, enkidu.model, enkidu.device).detach() for x in audios_dev]

    n = max(len(audios_dev), 1)
    t0 = time.time()
    history = []

    for step in range(enkidu.steps):
        opt.zero_grad()
        loss_sum = 0.0
        cos_sum = 0.0
        for x, e in zip(audios_dev, clean_embs):
            y = add_noise_paper(enkidu, x, d_r, d_i, random_offset=True,
                                mask_ratio=getattr(enkidu, "mask_ratio", 0.3))
            eh = Enkidu.extract_embedding(y, enkidu.model, enkidu.device)
            # 论文 Eq.3 破坏特征损失：最大化 L2 距离 => 最小化 (1 - MSE)（与上游 enkidu.py:267 一致）
            lfea = 1.0 - F.mse_loss(e, eh)
            lper = Enkidu.perceptual_loss(x, y)
            loss_i = lfea + lambda_perceptual * lper
            # 按 Alg.1 `∇ ← ∇ + ∇L` 直接累加梯度（不除 n，避免被 Adam weight_decay=0.2 压过）
            loss_i.backward()
            loss_sum += float(loss_i.detach().item())
            cos_sum += float(F.cosine_similarity(e, eh.detach()).mean().item())
        opt.step()
        if eps is not None:
            with torch.no_grad():
                d_r.clamp_(-eps, eps)
                d_i.clamp_(-eps, eps)
        mean_loss = loss_sum / n
        mean_cos = cos_sum / n
        history.append({"step": step + 1, "loss": round(mean_loss, 4), "cos_sim": round(mean_cos, 4)})
        if not quiet and ((step + 1) % 5 == 0 or step == 0 or step + 1 == enkidu.steps):
            elapsed = time.time() - t0
            eta = elapsed / (step + 1) * (enkidu.steps - step - 1)
            print(f"[paper] step {step + 1}/{enkidu.steps} loss={mean_loss:.4f} "
                  f"cos={mean_cos:.4f} elapsed={elapsed:.1f}s eta={eta:.0f}s", flush=True)

    meta = {
        "align": "paper",
        "init": "normal(0,1)",
        "loss": "1 - mse(e, eh) + lambda*lper",
        "smoother": "freq_smooth(k=5)",
        "tiling": "full-frame mod",
        "temporal_aug": True,
        "mask_ratio_train": getattr(enkidu, "mask_ratio", 0.3),
        "eps": eps,
        "final_loss": history[-1]["loss"] if history else None,
        "final_train_cos": history[-1]["cos_sim"] if history else None,
        "delta_absmax": round(float(max(d_r.abs().max(), d_i.abs().max())), 4),
    }
    return d_r.detach(), d_i.detach(), meta
