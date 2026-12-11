"""按论文 Eq.4/5 计算 SPR / DPR（a009 Table 2 的核心指标）。

定义（论文 §3.3）：
    SPR = E[ 1( SV( G(x̃, t); θ ) = 0 ) ]     克隆音 vs **受保护音** 被判为不同说话人
    DPR = E[ 1( SV( G(x) ; θ )  = 0 ) ]      克隆音 vs **原始音**   被判为不同说话人
其中 G 是 TTS 克隆（6 个），SV 是 ASV（5 个，阈值见 Table 3）。

与 `evaluate_a009.py` 的 `spr_proxy` 的区别：那个只是 `SECS(x, x̃) < 阈值`，
**没有克隆步骤**，不能叫 SPR/DPR。

用法（准备阶段可先 --dry-run 只打印将要做什么）：
    python tools/spr_dpr.py --manifest librispeech_spk4446_n100 \
        --protected results/runs/<run>/audio --tts your_tts --asv ecapa,xvector,resnet \
        --out results/spr_dpr.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.core.config import CONFIG  # noqa: E402
from src.core.io import load_audio, read_manifest  # noqa: E402
from src.core.metrics import wer  # noqa: E402


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    d = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-8
    return float(np.dot(a.reshape(-1), b.reshape(-1)) / d)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--protected", required=True, help="受保护音频目录（<id>_protected.wav 或按行号命名）")
    ap.add_argument("--tts", default="your_tts", help="逗号分隔；见 tools/tts_clone.py --list")
    ap.add_argument("--asv", default="ecapa", help="逗号分隔；见 src/core/asv.py")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true", help="只打印计划，不加载模型")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    path = args.manifest if os.path.isabs(args.manifest) else os.path.join(
        ROOT, "data", "manifests", f"{args.manifest}.jsonl")
    rows = [r for r in read_manifest(path) if r.get("split", "test") == "test"]
    if args.limit:
        rows = rows[: args.limit]
    tts_keys = [t.strip() for t in args.tts.split(",") if t.strip()]
    asv_keys = [a.strip() for a in args.asv.split(",") if a.strip()]

    print(f"manifest={path} n={len(rows)} tts={tts_keys} asv={asv_keys}")
    print(f"protected dir={args.protected}")
    if args.dry_run:
        print("dry-run：不加载 TTS/ASV。正式运行会逐条：TTS 克隆 -> ASV 打分 -> SPR/DPR")
        return 0

    from src.core.asv import THRESHOLDS, get as get_asv
    from src.plugins.a090.engine import A090Engine  # 复用 Whisper large-v3 做转写
    from tools.tts_clone import clone

    eng = A090Engine()
    eng.load()
    asvs = {k: get_asv(k, "cpu") for k in asv_keys}

    per = {(t, a): {"spr": [], "dpr": [], "wer": []} for t in tts_keys for a in asv_keys}
    for i, r in enumerate(rows):
        x = load_audio(os.path.join(ROOT, r["path"]), sr=16000)
        prot_path = os.path.join(args.protected, f"{i:02d}_protected.wav")
        if not os.path.exists(prot_path):
            print(f"[skip] {prot_path} 不存在")
            continue
        xp = load_audio(prot_path, sr=16000)
        text = eng.transcribe(x).strip()
        for t in tts_keys:
            wav, sr, _meta = clone(t, text, ref_wav=prot_path)
            if sr != 16000:
                from src.core.io import Audio, resample

                wav = resample(Audio(wav=wav, sr=sr), 16000).wav
            for a in asv_keys:
                m = asvs[a]
                s_prot = _cos(m.embed(wav), m.embed(xp.wav))
                s_orig = _cos(m.embed(wav), m.embed(x.wav))
                per[(t, a)]["spr"].append(1.0 if s_prot < THRESHOLDS[a] else 0.0)
                per[(t, a)]["dpr"].append(1.0 if s_orig < THRESHOLDS[a] else 0.0)
        print(f"[{i + 1}/{len(rows)}] {r['path']}")

    table = []
    for (t, a), v in per.items():
        if not v["spr"]:
            continue
        table.append({
            "tts": t, "asv": a, "n": len(v["spr"]),
            "SPR": round(float(np.mean(v["spr"])), 4),
            "DPR": round(float(np.mean(v["dpr"])), 4),
            "threshold": THRESHOLDS[a],
        })
        print(f"{t:14s} {a:8s} n={len(v['spr']):3d} SPR={table[-1]['SPR']:.3f} DPR={table[-1]['DPR']:.3f}")

    out = args.out or os.path.join(ROOT, "results", "spr_dpr.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump({"manifest": os.path.basename(path), "tts": tts_keys, "asv": asv_keys,
               "table": table}, open(out, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print("->", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
