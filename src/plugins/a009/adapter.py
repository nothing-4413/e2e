"""a009（Enkidu）适配器：通用频域扰动（UFP）的"一次性训练 + 实时叠加"。

与 a001 的本质区别：
- a001 是**逐条**优化 500 步（一条音频一次优化，RTF>1，不能实时）；
- a009 是**一次性**优化一个可复用的频域扰动 δ（对所有人都能用），之后每条音频只是
  STFT → 平铺相加 → 加 Wiener 平滑 → iSTFT，所以能做到"实时"（RTC<0.001）。

因此本适配器的 `protect()` 分两段：`fit()`（慢，一次）与 `apply()`（快，每条）。
"""
from __future__ import annotations

import hashlib
import os
import sys
import time

import numpy as np

from src.core.config import CONFIG, Config
from src.core.io import Audio
from src.core.seeds import seed_everything

ENKIDU_DIR = os.path.join(os.path.dirname(CONFIG.upstream), "Enkidu")


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class A009Adapter:
    slug = "a009"
    title = "Enkidu（通用频域扰动 UFP，可实时）"
    supports = {"protect", "transcribe"}
    sample_rate = 16000

    def __init__(self, cfg: Config | None = None):
        self.cfg = cfg or CONFIG
        self.device = None
        self.model = None
        self.enkidu = None
        self.noise = None  # (real, imag)
        self.fit_meta: dict = {}

    # ------------------------------------------------------------ 生命周期
    def load(self, device: str | None = None) -> None:
        if self.enkidu is not None and device in (None, self.device):
            return
        self.device = device or self.cfg.resolve_device()
        if ENKIDU_DIR not in sys.path:
            sys.path.insert(0, ENKIDU_DIR)
        from core import Enkidu  # noqa: PLC0415

        from src.core.metrics import SpeakerEmbedder  # noqa: PLC0415

        # 复用 a001 也用的 ECAPA 单例（speechbrain 的 symlink 问题已在 metrics 里处理）
        self.model = SpeakerEmbedder.get(device=self.device, savedir=os.path.join(self.cfg.root, "checkpoints", "ecapa")).model
        self.enkidu = Enkidu(
            model=self.model,
            steps=self.cfg.enkidu_steps,
            alpha=self.cfg.enkidu_alpha,
            mask_ratio=self.cfg.enkidu_mask_ratio,
            frame_length=self.cfg.enkidu_frame_length,
            noise_level=self.cfg.enkidu_noise_level,
            noise_smooth=self.cfg.enkidu_noise_smooth,
            sample_rate=self.sample_rate,
            device=self.device,
        )

    def fingerprint(self) -> str:
        parts = [
            self.slug,
            str(self.cfg.enkidu_steps),
            f"{self.cfg.enkidu_alpha}",
            f"{self.cfg.enkidu_mask_ratio}",
            str(self.cfg.enkidu_frame_length),
            f"{self.cfg.enkidu_noise_level}",
            str(self.cfg.enkidu_noise_smooth),
            str(self.cfg.device),
        ]
        ecapa = os.path.join(self.cfg.checkpoints, "ecapa", "embedding_model.ckpt")
        parts.append(_sha256(ecapa)[:12] if os.path.exists(ecapa) else "ecapa:missing")
        parts.append(_sha256(os.path.join(ENKIDU_DIR, "core", "enkidu.py"))[:12])
        return hashlib.sha256("|".join(parts).encode()).hexdigest()[:16]

    def set_device(self, device: str) -> None:
        """把模型 / 窗函数 / 已学好的 UFP 一起搬设备（CPU 实时性对比要用）。"""
        if self.enkidu is None:
            self.device = device
            return
        self.enkidu.device = device
        self.enkidu.window = self.enkidu.window.to(device)
        self.enkidu.model.to(device)
        if self.noise is not None:
            self.noise = (self.noise[0].to(device), self.noise[1].to(device))
        self.device = device

    # ------------------------------------------------------------ 一次性训练
    def fit(self, audios: list[Audio], tag: str = "ufp", quiet: bool = True) -> dict:
        """用一批音频优化通用频域扰动。audios 会统一到 16 kHz 单声道。"""
        self.load()
        import io
        import contextlib

        import torch
        from src.core.io import resample

        seed_everything(self.cfg.seed, "enkidu", tag)
        tensors = []
        for a in audios:
            a16 = resample(a, self.sample_rate)
            tensors.append(torch.from_numpy(a16.wav).float().reshape(1, -1))

        t0 = time.time()
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            real, imag = self.enkidu(tensors)
        elapsed = time.time() - t0
        self.noise = (real, imag)
        self.fit_meta = {
            "n_train": len(tensors),
            "train_seconds": round(elapsed, 2),
            "steps": self.cfg.enkidu_steps,
            "frame_length": self.cfg.enkidu_frame_length,
            "noise_level": self.cfg.enkidu_noise_level,
            "float_range": round(float(real.abs().max()), 4),
            "log_tail": buf.getvalue().strip().splitlines()[-3:],
        }
        self.save_ufp()
        return self.fit_meta

    # ------------------------------------------------------------ UFP 缓存
    def ufp_path(self) -> str:
        d = os.path.join(self.cfg.checkpoints, "a009")
        return os.path.join(
            d, f"ufp_s{self.cfg.enkidu_steps}_L{self.cfg.enkidu_frame_length}_n{self.cfg.enkidu_train_samples}.npz"
        )

    def save_ufp(self) -> str | None:
        if self.noise is None:
            return None
        p = self.ufp_path()
        os.makedirs(os.path.dirname(p), exist_ok=True)
        np.savez_compressed(p, real=self.noise[0].cpu().numpy(), imag=self.noise[1].cpu().numpy())
        return p

    def load_ufp(self) -> bool:
        """有缓存就直接用（部署时不必每次重训）。"""
        p = self.ufp_path()
        if not os.path.exists(p):
            return False
        import torch

        d = np.load(p)
        self.noise = (torch.from_numpy(d["real"]).float(), torch.from_numpy(d["imag"]).float())
        if self.device:
            self.noise = (self.noise[0].to(self.device), self.noise[1].to(self.device))
        self.fit_meta = {"loaded_from": p}
        return True

    # ------------------------------------------------------------ 逐条叠加
    def apply(self, audio: Audio, noise_level: float | None = None,
              noise_smooth: bool | None = None) -> tuple[Audio, dict]:
        """把已训练好的 UFP 叠加到任意长度音频上（实时路径）。"""
        if self.noise is None:
            raise RuntimeError("请先 fit() 得到 UFP，或加载已缓存的 UFP")
        import torch
        from src.core.io import resample

        a16 = resample(audio, self.sample_rate)
        wave = torch.from_numpy(a16.wav).float().reshape(1, -1)
        lvl = self.cfg.enkidu_noise_level if noise_level is None else noise_level
        smooth = self.cfg.enkidu_noise_smooth if noise_smooth is None else noise_smooth
        old_level = self.enkidu.noise_level
        self.enkidu.noise_level = lvl
        try:
            t0 = time.time()
            out = self.enkidu.add_noise(wave.to(self.device), self.noise[0], self.noise[1],
                                        mask_ratio=0.0, random_offset=False, noise_smooth=smooth)
            elapsed = time.time() - t0
        finally:
            self.enkidu.noise_level = old_level
        wav = out.detach().cpu().numpy().reshape(-1)
        n = min(len(wav), len(a16.wav))
        from src.core.metrics import snr_db

        meta = {
            "slug": self.slug,
            "rtc": elapsed / max(a16.duration, 1e-9),
            "elapsed_s": elapsed,
            "duration_s": a16.duration,
            "snr_db": snr_db(a16.wav[:n], wav[:n]),
            "noise_level": lvl,
            "noise_smooth": smooth,
        }
        return Audio(wav=wav.astype(np.float32), sr=self.sample_rate), meta

    # 与 a001 同名的统一接口
    def protect(self, audio: Audio, tag: str = "", **kw) -> tuple[Audio, dict]:
        if self.noise is None:
            raise RuntimeError("a009 需要先 fit()（训练通用扰动），再 protect()")
        return self.apply(audio, **kw)

    def transcribe(self, audio: Audio, engine: str = "whisper") -> str:
        """Enkidu 的保护目标是"克隆不出本人"，不改语义，所以转写用于验证可懂度。"""
        import torch  # noqa: F401
        import tempfile

        import whisper
        from src.core.io import save_audio

        if not hasattr(self, "_whisper") or self._whisper is None:
            from src.plugins.a001.adapter import _ensure_whisper_weights

            root = os.path.join(self.cfg.checkpoints, "whisper")
            _ensure_whisper_weights(self.cfg.whisper_model, root)
            self._whisper = whisper.load_model(self.cfg.whisper_model, device=self.device, download_root=root)
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "x.wav")
            save_audio(p, audio)
            return self._whisper.transcribe(p, language="en")["text"]

    def describe(self) -> dict:
        return {
            "slug": self.slug,
            "title": self.title,
            "supports": sorted(self.supports),
            "sample_rate": self.sample_rate,
            "fingerprint": self.fingerprint(),
        }
