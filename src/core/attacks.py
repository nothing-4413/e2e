"""信道/攻击模拟：复现论文 §4.6 的可复现子集 + 社交平台链路（加分项 L1/L2）。

全部实现遵循"同一参数 → 同一输出"，音频一律先落到 16 k 再处理。
"""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile

import numpy as np

from .io import Audio, load_audio, resample, save_audio


def _ffmpeg() -> str:
    exe = os.environ.get("FFMPEG_BIN")
    if exe and os.path.exists(exe):
        return exe
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as e:  # noqa: BLE001
        raise RuntimeError("找不到 ffmpeg：请安装 ffmpeg 或 pip install imageio-ffmpeg") from e


def _run(cmd: list[str]) -> None:
    p = subprocess.run(cmd, capture_output=True)
    if p.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {' '.join(cmd)}\n{p.stderr.decode('utf-8', 'ignore')[-800:]}")


def codec_roundtrip(audio: Audio, fmt: str, bitrate: str | None = None) -> Audio:
    """经 ffmpeg 编解码一次（mp3/aac/opus/amr 等），返回解码后的 16 k 音频。"""
    with tempfile.TemporaryDirectory() as td:
        src = os.path.join(td, "in.wav")
        save_audio(src, audio)
        dst = os.path.join(td, f"out.{fmt}")
        cmd = [_ffmpeg(), "-y", "-loglevel", "error", "-i", src]
        if bitrate:
            cmd += ["-b:a", bitrate]
        cmd += [dst]
        _run(cmd)
        out = load_audio(dst, sr=None)
        return out


def mp3(audio: Audio, kbps: int = 128) -> Audio:
    return codec_roundtrip(audio, "mp3", f"{kbps}k")


def aac(audio: Audio, kbps: int = 128) -> Audio:
    return codec_roundtrip(audio, "m4a", f"{kbps}k")


def opus(audio: Audio, kbps: int = 16) -> Audio:
    return codec_roundtrip(audio, "opus", f"{kbps}k")


def resample_to(audio: Audio, sr: int) -> Audio:
    """降采样再升采样（模拟微信/电话带宽）。"""
    low = resample(audio, sr)
    return resample(low, audio.sr)


def gain(audio: Audio, db: float) -> Audio:
    return Audio(wav=np.clip(audio.wav * (10 ** (db / 20.0)), -1, 1).astype(np.float32), sr=audio.sr)


def add_noise(audio: Audio, snr: float = 20.0, seed: int = 0) -> Audio:
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(len(audio.wav)).astype(np.float32)
    p_sig = float(np.mean(audio.wav**2)) + 1e-12
    p_noise = float(np.mean(noise**2)) + 1e-12
    scale = np.sqrt(p_sig / (10 ** (snr / 10.0)) / p_noise)
    return Audio(wav=np.clip(audio.wav + noise * scale, -1, 1).astype(np.float32), sr=audio.sr)


def crop(audio: Audio, seconds: float = 3.0) -> Audio:
    n = int(seconds * audio.sr)
    return Audio(wav=audio.wav[:n].copy(), sr=audio.sr)


def speed(audio: Audio, factor: float = 1.05) -> Audio:
    """变速不变调（resample + 时间拉伸近似）：与 ffmpeg atempo 等价。"""
    with tempfile.TemporaryDirectory() as td:
        src = os.path.join(td, "in.wav")
        dst = os.path.join(td, "out.wav")
        save_audio(src, audio)
        _run([_ffmpeg(), "-y", "-loglevel", "error", "-i", src, "-filter:a", f"atempo={factor}", dst])
        return load_audio(dst, sr=None)


def lowpass(audio: Audio, cutoff: int = 6400) -> Audio:
    """模拟 AMR-WB / 电话带宽（论文 §4.6 的 LPF）。"""
    from scipy.signal import butter, sosfiltfilt

    sos = butter(8, cutoff, btype="low", fs=audio.sr, output="sos")
    return Audio(wav=sosfiltfilt(sos, audio.wav).astype(np.float32), sr=audio.sr)


def bandpass(audio: Audio, low: int = 300, high: int = 3400) -> Audio:
    from scipy.signal import butter, sosfiltfilt

    sos = butter(8, [low, high], btype="band", fs=audio.sr, output="sos")
    return Audio(wav=sosfiltfilt(sos, audio.wav).astype(np.float32), sr=audio.sr)


# 名称 → (函数, 说明)；UI 与 eval_matrix 共用这一张表
REGISTRY = {
    "none": (lambda a, **k: a, "无攻击"),
    "mp3_128": (lambda a, **k: mp3(a, 128), "MP3 128 kbps"),
    "mp3_64": (lambda a, **k: mp3(a, 64), "MP3 64 kbps"),
    "mp3_32": (lambda a, **k: mp3(a, 32), "MP3 32 kbps"),
    "aac_128": (lambda a, **k: aac(a, 128), "AAC 128 kbps"),
    "opus_16": (lambda a, **k: opus(a, 16), "Opus 16 kbps（微信语音近似）"),
    "resample_16k": (lambda a, **k: resample_to(a, 16000), "降采样到 16 kHz"),
    "resample_8k": (lambda a, **k: resample_to(a, 8000), "降采样到 8 kHz"),
    "gain_-6db": (lambda a, **k: gain(a, -6.0), "增益 -6 dB"),
    "noise_20db": (lambda a, **k: add_noise(a, 20.0, seed=k.get("seed", 0)), "加噪 SNR 20 dB"),
    "crop_3s": (lambda a, **k: crop(a, 3.0), "裁剪到前 3 秒"),
    "speed_1.05": (lambda a, **k: speed(a, 1.05), "变速 1.05×"),
    "lpf_6k4": (lambda a, **k: lowpass(a, 6400), "低通 6.4 kHz"),
    "bandpass_telephone": (lambda a, **k: bandpass(a, 300, 3400), "电话带宽带通"),
}


def apply_attack(audio: Audio, kind: str, **kwargs) -> Audio:
    if kind not in REGISTRY:
        raise KeyError(f"unknown attack: {kind}; 可选 {list(REGISTRY)}")
    return REGISTRY[kind][0](audio, **kwargs)


def list_attacks() -> list[dict]:
    return [{"kind": k, "desc": v[1]} for k, v in REGISTRY.items()]
