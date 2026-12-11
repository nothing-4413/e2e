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


def _engine():
    """整个进程复用一个 A090Engine（加载 Toucan/Whisper 要 20 s）。"""
    global _ENG
    if _ENG is None:
        from src.plugins.a090.engine import A090Engine

        _ENG = A090Engine()
        _ENG.load()
    return _ENG


_ENG = None


def _embedder():
    return SpeakerEmbedder.get(device="cpu", savedir=os.path.join(ROOT, "checkpoints", "ecapa"))


def clone_toucan(protected, text: str | None, eng=None):
    """用 IMS-Toucan 做零样本克隆：参考音频的 ECAPA → 合成。返回 (wav, 文本, 引擎)。"""
    eng = eng or _engine()
    text = text or eng.transcribe(protected)
    emb = eng.embed(protected.wav)
    wav = eng.synthesize(text, emb)
    return np.asarray(wav, dtype=np.float32).reshape(-1), text, eng


def batch(args) -> int:
    """对一个已存在的 run 目录做 Table 2 口径评估：逐条克隆 + WER/SIM。

    只读该 run 的 `audio/*_protected.wav` 与配套 manifest，不重新跑保护
    （保护那一步属于"复现"，见 papers/a001/repro.md）。
    """
    import re

    from src.core.io import read_manifest

    run_dir = args.run if os.path.isabs(args.run) else os.path.join(ROOT, args.run)
    audio_dir = os.path.join(run_dir, "audio")
    files = sorted(f for f in os.listdir(audio_dir) if f.endswith("_protected.wav")) if os.path.isdir(audio_dir) else []
    if not files:
        print(f"{audio_dir} 里没有 *_protected.wav")
        return 2
    if args.limit:
        files = files[: args.limit]

    rows = []
    if args.manifest:
        mp = args.manifest if os.path.isabs(args.manifest) else os.path.join(ROOT, "data", "manifests", f"{args.manifest}.jsonl")
        rows = read_manifest(mp)

    eng = _engine()
    emb_model = _embedder()
    out_dir = os.path.join(run_dir, "clones")
    os.makedirs(out_dir, exist_ok=True)
    results = []
    for f in files:
        idx = int(re.match(r"(\d+)_protected", f).group(1))
        prot = load_audio(os.path.join(audio_dir, f), sr=16000)
        if args.tts == "gsv":
            wav, text, _ = clone_gsv(prot, None)
        else:
            wav, text, _ = clone_toucan(prot, None, eng)
        save_audio(os.path.join(out_dir, f), type(prot)(wav=wav, sr=16000))
        hyp = eng.transcribe(type(prot)(wav=wav, sr=16000))
        rec = {"id": idx, "protected": os.path.relpath(os.path.join(audio_dir, f), ROOT).replace("\\", "/"),
               "dur_clone": round(len(wav) / 16000, 3),
               "wer_clone": round(wer(text, hyp), 4),
               "sim_protected_clone": round(emb_model.similarity(prot.wav[: min(len(prot.wav), len(wav))],
                                                                 wav[: min(len(prot.wav), len(wav))], sr=16000), 4)}
        if idx < len(rows):
            orig = load_audio(os.path.join(ROOT, rows[idx]["path"]), sr=16000)
            n = min(len(orig.wav), len(wav))
            rec["sim_orig_clone"] = round(emb_model.similarity(orig.wav[:n], wav[:n], sr=16000), 4)
        results.append(rec)
        print(f"[{idx}] clone {rec['dur_clone']}s WER={rec['wer_clone']} "
              f"SIM(prot,clone)={rec['sim_protected_clone']} SIM(orig,clone)={rec.get('sim_orig_clone')}")

    summary = {
        "tts": args.tts,
        "run": os.path.relpath(run_dir, ROOT).replace("\\", "/"),
        "n": len(results),
        "wer_clone": round(float(np.mean([r["wer_clone"] for r in results])), 4),
        "sim_orig_clone": round(float(np.mean([r["sim_orig_clone"] for r in results if "sim_orig_clone" in r])), 4)
        if any("sim_orig_clone" in r for r in results) else None,
        "samples": results,
    }
    path = os.path.join(run_dir, "table2_toucan.json")
    json.dump(summary, open(path, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(json.dumps({k: v for k, v in summary.items() if k != "samples"}, ensure_ascii=False, indent=2))
    print("->", path)
    return 0


_GSV = None


def clone_gsv(protected, text: str | None):
    """GSV 零样本克隆：上游 api.get_tts_wav(ref=受保护音频, prompt_text=它的转写, text)。

    与论文 Table 2 的"攻击者拿到公开音频后克隆"一致：参考音频是**受保护**的那条。
    """
    global _GSV
    import tempfile

    from src.core.io import save_audio
    from tools.gsv_backend import GSVCloner

    eng = _engine()
    prompt = eng.transcribe(protected).strip()
    text = text or prompt
    lang = "zh" if any("\u4e00" <= c <= "\u9fff" for c in text) else "en"
    if _GSV is None:
        _GSV = GSVCloner(device="cuda" if CONFIG.resolve_device() == "cuda" else "cpu")
    with tempfile.TemporaryDirectory() as td:
        ref = os.path.join(td, "ref.wav")
        save_audio(ref, protected)
        sr, wav = _GSV.clone(ref, prompt, text, language=lang)
    wav = np.asarray(wav)
    if wav.dtype == np.int16:
        wav = wav.astype(np.float32) / 32768.0
    else:
        wav = wav.astype(np.float32)
    # GSV v2 输出是 32 kHz，必须按真实 sr 重采样回 16 kHz（否则时长/相似度全错）
    from src.core.io import Audio, resample

    wav = resample(Audio(wav=wav.reshape(-1), sr=int(sr)), 16000).wav
    return wav, text, eng


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--orig", default="", help="原始（未保护）音频，用于算 SIM")
    ap.add_argument("--protected", default="", help="受保护音频，作为克隆参考")
    ap.add_argument("--run", default="", help="批量模式：从已有 run 目录读 audio/*_protected.wav")
    ap.add_argument("--manifest", default="", help="批量模式配套的 manifest（提供原始 path）")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="", help="克隆音输出（批量模式为目录）")
    ap.add_argument("--text", default="", help="要合成的文本（默认用 Whisper 转写受保护音频）")
    ap.add_argument("--tts", default="toucan", choices=["toucan", "gsv"])
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    if args.run:
        return batch(args)
    if not (args.orig and args.protected):
        print("需要 --orig 与 --protected（或用 --run 批量）")
        return 2

    orig = load_audio(args.orig, sr=16000)
    prot = load_audio(args.protected, sr=16000)
    t0 = time.time()
    if args.tts == "toucan":
        wav, text, eng = clone_toucan(prot, args.text or None)
    else:
        wav, text, eng = clone_gsv(prot, args.text or None)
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
