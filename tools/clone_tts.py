"""Table 2 协议的"克隆"工具：用一条（受保护）音频当参考，克隆出语音并量 WER / SIM。

论文 a001 Table 2 的口径：
    攻击者拿到公开发布的音频 x' → 零样本 TTS 克隆 G(x') → 用 Whisper 转写克隆音算 WER（越高越好），
    用 ECAPA 算原说话人与克隆音的相似度 SIM（越低越好）。

本工具把"TTS"做成可替换后端：
  --tts toucan   （默认）用 a090 引擎里的 IMS-Toucan：ECAPA(x') → 说话人 embedding → 合成。
                 纯 CPU 可跑，约 1–2 分钟/条；这是目前唯一**本地可运行**的零样本 TTS。
  --tts gsv      GSV 零样本克隆（需要 chinese-hubert + chinese-roberta-wwm-ext-large，
                 见 tools/fetch_gsv_extra.py；代码路径已留，未在本机验证）。
  --tts styletts2 预留（StyleTTS2 权重与代码都在 third_party/E2E-VGuard/tts_models/styletts2）。

用法：
    python tools/clone_tts.py --orig x.wav --protected x_protected.wav --out clone.wav
    python tools/clone_tts.py --orig x.wav --protected x_protected.wav --text "the text" --json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.core.config import CONFIG  # noqa: E402  （最先 import：设置 HF_HOME）
from src.core.io import load_audio, save_audio  # noqa: E402
from src.core.metrics import SpeakerEmbedder, wer  # noqa: E402


def _embedder():
    return SpeakerEmbedder.get(device="cpu", savedir=os.path.join(ROOT, "checkpoints", "ecapa"))


def clone_toucan(protected, text: str | None):
    """用 IMS-Toucan 做零样本克隆：参考音频的 ECAPA → 合成。返回 (wav, 文本, 引擎)。"""
    from src.plugins.a090.engine import A090Engine

    eng = A090Engine()
    eng.load()
    text = text or eng.transcribe(protected)
    emb = eng.embed(protected.wav)
    wav = eng.synthesize(text, emb)
    return np.asarray(wav, dtype=np.float32).reshape(-1), text, eng


def clone_gsv(protected, text: str | None):
    """GSV 零样本克隆（代码路径，未在本机验证）。"""
    raise NotImplementedError(
        "GSV clone 需要 chinese-hubert-base + chinese-roberta-wwm-ext-large + g2p_en；\n"
        "先跑 `python tools/fetch_gsv_extra.py`，再把 tts_models/gsv/api.py 的 get_tts_wav 接进来。"
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--orig", required=True, help="原始（未保护）音频，用于算 SIM")
    ap.add_argument("--protected", required=True, help="受保护音频，作为克隆参考")
    ap.add_argument("--out", default="", help="克隆音输出（默认 results/cases/<name>_clone.wav）")
    ap.add_argument("--text", default="", help="要合成的文本（默认用 Whisper 转写受保护音频）")
    ap.add_argument("--tts", default="toucan", choices=["toucan", "gsv"])
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    orig = load_audio(args.orig, sr=16000)
    prot = load_audio(args.protected, sr=16000)
    t0 = time.time()
    if args.tts == "toucan":
        wav, text, eng = clone_toucan(prot, args.text or None)
    else:
        wav, text = clone_gsv(prot, args.text or None)
        eng = None
    elapsed = time.time() - t0

    out = args.out or os.path.join(ROOT, "results", "cases", f"{os.path.splitext(os.path.basename(args.orig))[0]}_clone.wav")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    save_audio(out, type(prot)(wav=wav, sr=16000))

    emb = _embedder()
    n1 = min(len(orig.wav), len(prot.wav))
    n2 = min(len(orig.wav), len(wav))
    hyp = ""
    if eng is not None:
        try:
            hyp = eng.transcribe(type(prot)(wav=wav, sr=16000))
        except Exception as e:  # noqa: BLE001
            hyp = f"<transcribe failed: {type(e).__name__}>"
    res = {
        "tts": args.tts,
        "text": text,
        "out": os.path.relpath(out, ROOT).replace("\\", "/"),
        "dur_orig": round(orig.duration, 3),
        "dur_protected": round(prot.duration, 3),
        "dur_clone": round(len(wav) / 16000, 3),
        "sim_orig_clone": round(emb.similarity(orig.wav[:n2], wav[:n2], sr=16000), 4),
        "sim_orig_protected": round(emb.similarity(orig.wav[:n1], prot.wav[:n1], sr=16000), 4),
        "wer_clone_vs_text": round(wer(text, hyp), 4) if hyp else None,
        "clone_transcript": hyp,
        "elapsed_s": round(elapsed, 1),
    }
    print(json.dumps(res, ensure_ascii=False, indent=2) if args.json else
          f"clone -> {res['out']}  SIM(orig,clone)={res['sim_orig_clone']}  {res['elapsed_s']}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
