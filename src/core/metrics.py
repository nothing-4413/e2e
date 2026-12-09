"""评测指标：SNR / PESQ / STOI / WER / 声纹相似度。

口径说明（papers/a001/repro.md D005）：
- 所有指标在 16 kHz 上计算（PESQ 宽带模式要求 16 k）；
- WER 为词级编辑距离，标点与大小写归一后计算；
- SIM 用 ECAPA-TDNN 余弦相似度（论文 §4.1）。
"""
from __future__ import annotations

import re
from typing import Iterable

import numpy as np


# ---------------------------------------------------------------- 基础信号指标
def snr_db(clean: np.ndarray, other: np.ndarray) -> float:
    n = min(len(clean), len(other))
    clean, other = clean[:n], other[:n]
    noise = other - clean
    sp = float(np.sum(clean.astype(np.float64) ** 2))
    np_ = float(np.sum(noise.astype(np.float64) ** 2))
    if np_ < 1e-12:
        return float("inf")
    return float(10.0 * np.log10(sp / np_))


def pesq_score(clean: np.ndarray, other: np.ndarray, sr: int = 16000, mode: str = "wb") -> float:
    """优先用官方 `pesq` 包（需要 C 编译器）；没有则退到 torchmetrics 的纯 torch 实现。

    两者都是 ITU-T P.862 的参考实现，数值差异在 1e-3 量级（见 repro.md D015）。
    """
    n = min(len(clean), len(other))
    try:
        from pesq import pesq

        return float(pesq(sr, clean[:n].astype(np.float64), other[:n].astype(np.float64), mode))
    except Exception:  # noqa: BLE001
        pass
    try:
        import torch
        from torchmetrics.functional.audio.pesq import perceptual_evaluation_speech_quality

        c = torch.from_numpy(clean[:n].astype(np.float32)).unsqueeze(0)
        o = torch.from_numpy(other[:n].astype(np.float32)).unsqueeze(0)
        return float(perceptual_evaluation_speech_quality(c, o, sr, mode=mode))
    except Exception:  # noqa: BLE001
        return float("nan")


def stoi_score(clean: np.ndarray, other: np.ndarray, sr: int = 16000) -> float:
    from pystoi import stoi

    n = min(len(clean), len(other))
    try:
        return float(stoi(clean[:n], other[:n], sr, extended=False))
    except Exception:  # noqa: BLE001
        return float("nan")


# ---------------------------------------------------------------- 文本指标
_PUNCT = re.compile(r"[^\w\s']", flags=re.UNICODE)


def normalize_text(text: str) -> str:
    text = text.lower().strip()
    text = _PUNCT.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()


def wer(ref: str, hyp: str) -> float:
    r = normalize_text(ref).split()
    h = normalize_text(hyp).split()
    if not r:
        return 0.0 if not h else 1.0
    # 词级 Levenshtein
    d = np.zeros((len(r) + 1, len(h) + 1), dtype=np.int32)
    d[:, 0] = np.arange(len(r) + 1)
    d[0, :] = np.arange(len(h) + 1)
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            cost = 0 if r[i - 1] == h[j - 1] else 1
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + cost)
    return float(d[len(r), len(h)] / len(r))


def wer_percent(ref: str, hyp: str) -> float:
    """论文表格口径：WER 以百分数报告，且允许 >100（替换/插入多）。"""
    return 100.0 * wer(ref, hyp)


# ---------------------------------------------------------------- 声纹相似度
class SpeakerEmbedder:
    """ECAPA-TDNN（speechbrain），论文 §4.1 指定。懒加载 + 单例。"""

    _instance = None

    def __init__(self, device: str = "cpu", savedir: str | None = None):
        import pathlib
        import shutil

        import torch
        from speechbrain.inference.speaker import EncoderClassifier

        self.torch = torch
        self.device = device
        kwargs = {"run_opts": {"device": device}}
        if savedir:
            kwargs["savedir"] = savedir

        # speechbrain 1.0 的 fetch 用 symlink 把 HF 缓存链接到 savedir；Windows 非管理员会
        # 抛 WinError 1314。这里只在本次调用期间把 symlink_to 换成 copy（D016）。
        _orig_symlink = pathlib.Path.symlink_to
        is_win = __import__("os").name == "nt"

        def _copy_instead(self, target, target_is_directory=False):  # noqa: ANN001
            shutil.copy(str(target), str(self))

        if is_win:
            pathlib.Path.symlink_to = _copy_instead
        try:
            self.model = EncoderClassifier.from_hparams(
                source="speechbrain/spkrec-ecapa-voxceleb", **kwargs
            )
        finally:
            pathlib.Path.symlink_to = _orig_symlink

    @classmethod
    def get(cls, device: str = "cpu", savedir: str | None = None) -> "SpeakerEmbedder":
        if cls._instance is None:
            cls._instance = cls(device=device, savedir=savedir)
        return cls._instance

    def embed(self, wav: np.ndarray, sr: int = 16000) -> np.ndarray:
        import torch

        if sr != 16000:
            raise ValueError("ECAPA 要求 16 kHz")
        t = torch.from_numpy(wav.astype(np.float32)).unsqueeze(0)
        with torch.no_grad():
            emb = self.model.encode_batch(t.to(self.device))
        return emb.squeeze().detach().cpu().numpy()

    def similarity(self, wav_a: np.ndarray, wav_b: np.ndarray, sr: int = 16000) -> float:
        a = self.embed(wav_a, sr)
        b = self.embed(wav_b, sr)
        denom = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-8
        return float(np.dot(a, b) / denom)


def mean(xs: Iterable[float]) -> float:
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and np.isnan(x))]
    return float(np.mean(xs)) if xs else float("nan")
