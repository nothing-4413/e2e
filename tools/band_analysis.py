"""L3 机理分析：扰动落在哪些频带，经过压缩/重采样后还剩多少。

对每个攻击：band_energy(δ_attack) / band_energy(δ_clean)，按 1/3 倍频程近似分 8 段。
输出 PNG + JSON，直接进报告"原因分析"。
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.core import attacks as atk  # noqa: E402
from src.core.config import CONFIG  # noqa: E402
from src.core.io import load_audio  # noqa: E402

BANDS = [(0, 500), (500, 1000), (1000, 2000), (2000, 4000),
         (4000, 6000), (6000, 8000), (8000, 10000), (10000, 12000)]


def band_energy(delta: np.ndarray, sr: int, n_fft: int = 1024, hop: int = 256) -> np.ndarray:
    import librosa

    s = np.abs(librosa.stft(delta, n_fft=n_fft, hop_length=hop)) ** 2
    freqs = np.fft.rfftfreq(n_fft, 1 / sr)
    out = []
    for lo, hi in BANDS:
        mask = (freqs >= lo) & (freqs < hi)
        out.append(float(s[mask].sum()) if mask.any() else 0.0)
    return np.array(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean", required=True)
    ap.add_argument("--protected", required=True)
    ap.add_argument("--out", default="results/cases/band")
    ap.add_argument("--attacks", default="none,mp3_128,mp3_64,opus_16,resample_16k,resample_8k,lpf_6k4")
    args = ap.parse_args()

    c = load_audio(args.clean, sr=CONFIG.out_sr)
    p = load_audio(args.protected, sr=CONFIG.out_sr)
    n = min(len(c.wav), len(p.wav))
    clean, prot = c.wav[:n], p.wav[:n]
    base_delta = prot - clean
    base = band_energy(base_delta, c.sr)
    base_total = base.sum() + 1e-20

    rows = {}
    for kind in args.attacks.split(","):
        if kind == "none":
            attacked_p, attacked_c = p, c
        else:
            # 同一攻击同时作用在"原音"和"受保护音"上，再相减，才能把编码器对原音的失真抵消掉
            attacked_p = atk.apply_attack(p, kind)
            attacked_c = atk.apply_attack(c, kind)
        d = attacked_p.wav[:n] - attacked_c.wav[:n]
        e = band_energy(d, c.sr)
        rows[kind] = {
            "band_energy": [float(x) for x in e],
            "survival": [float(x / (b + 1e-20)) if b > 0 else 0.0 for x, b in zip(e, base)],
            "total_survival": float(e.sum() / base_total),
        }

    os.makedirs(args.out, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6), constrained_layout=True)
    x = np.arange(len(BANDS))
    labels = [f"{lo/1000:g}k-{hi/1000:g}k" for lo, hi in BANDS]

    axes[0].bar(x, base / base_total, color="#4f8cff")
    axes[0].set_xticks(x, labels, rotation=45)
    axes[0].set_title("原始扰动能量在各频带的占比")
    axes[0].set_ylabel("占比")

    for kind in args.attacks.split(","):
        if kind == "none":
            continue
        axes[1].plot(x, rows[kind]["survival"], marker="o", lw=1.2, label=kind)
    axes[1].set_xticks(x, labels, rotation=45)
    axes[1].axhline(0.5, ls="--", c="gray", lw=1)
    axes[1].set_title("攻击后各频带扰动的存活率（δ_attack / δ_clean）")
    axes[1].legend(fontsize=8)
    fig.savefig(os.path.join(args.out, "bands.png"), dpi=140)
    plt.close(fig)

    with open(os.path.join(args.out, "bands.json"), "w", encoding="utf-8") as f:
        json.dump({"bands": BANDS, "rows": rows}, f, indent=2, ensure_ascii=False)
    print(json.dumps({k: round(v["total_survival"], 4) for k, v in rows.items()},
                     ensure_ascii=False, indent=2))
    print(f"-> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
