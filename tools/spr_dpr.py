"""按论文 Eq.4/5 计算 SPR / DPR（a009 Table 2 的核心指标）。

    SPR = E[ 1( SV( G(x̃,t); θ ) = 0 ) ]   克隆音 vs **受保护音** 判为不同说话人
    DPR = E[ 1( SV( G(x)   ; θ ) = 0 ) ]   克隆音 vs **原始音**   判为不同说话人

架构：TTS 在独立 venv（`/opt/e2e-tts-venv`），ASV 在主 venv。所以本工具
**只读已经生成好的克隆音频**（由 `tools/tts_clone.py --batch` 产出），自己不再 import TTS。

目录约定：
    <clones>/<tts>/<idx>.wav            # tts_clone.py --batch 的输出
    <protected>/<idx>_protected.wav     # a009 的保护后音频（或验证用的替身）

用法：
    /opt/e2e-venv/bin/python tools/spr_dpr.py \
        --manifest librispeech_spk4446_n100 --clones results/clones \
        --protected results/protected --asv ecapa,resnet,campplus --limit 3
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.core.asv import THRESHOLDS, get as get_asv  # noqa: E402
from src.core.io import load_audio, read_manifest  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--clones", required=True, help="<dir>/<tts>/<idx>.wav")
    ap.add_argument("--protected", required=True, help="<idx>_protected.wav")
    ap.add_argument("--tts", default="", help="留空则自动发现 clones 下的子目录")
    ap.add_argument("--asv", default="ecapa")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    path = args.manifest if os.path.isabs(args.manifest) else os.path.join(
        ROOT, "data", "manifests", f"{args.manifest}.jsonl")
    rows = [r for r in read_manifest(path) if r.get("split", "test") == "test"]
    if args.limit:
        rows = rows[: args.limit]
    tts_keys = [t.strip() for t in args.tts.split(",") if t.strip()] or sorted(
        d for d in os.listdir(args.clones) if os.path.isdir(os.path.join(args.clones, d)))
    asv_keys = [a.strip() for a in args.asv.split(",") if a.strip()]
    print(f"manifest={os.path.basename(path)} n={len(rows)} tts={tts_keys} asv={asv_keys}")

    asvs = {k: get_asv(k, "cpu") for k in asv_keys}
    per = {(t, a): {"spr": [], "dpr": []} for t in tts_keys for a in asv_keys}

    for i, r in enumerate(rows):
        x = load_audio(os.path.join(ROOT, r["path"]), sr=16000)
        pp = os.path.join(args.protected, f"{i:02d}_protected.wav")
        if not os.path.exists(pp):
            print(f"[skip] 缺受保护音频 {pp}")
            continue
        xp = load_audio(pp, sr=16000)
        for t in tts_keys:
            cp = os.path.join(args.clones, t, f"{i:02d}.wav")
            if not os.path.exists(cp):
                print(f"[skip] 缺克隆 {cp}")
                continue
            c = load_audio(cp, sr=16000)
            for a in asv_keys:
                m = asvs[a]
                s_prot = m.similarity(c.wav, xp.wav)
                s_orig = m.similarity(c.wav, x.wav)
                per[(t, a)]["spr"].append(1.0 if s_prot < THRESHOLDS[a] else 0.0)
                per[(t, a)]["dpr"].append(1.0 if s_orig < THRESHOLDS[a] else 0.0)
        print(f"[{i + 1}/{len(rows)}] {os.path.basename(r['path'])}")

    table = []
    for (t, a), v in per.items():
        if not v["spr"]:
            continue
        table.append({"tts": t, "asv": a, "n": len(v["spr"]),
                      "SPR": round(float(np.mean(v["spr"])), 4),
                      "DPR": round(float(np.mean(v["dpr"])), 4),
                      "threshold": THRESHOLDS[a]})
        print(f"{t:14s} {a:8s} n={len(v['spr']):3d} SPR={table[-1]['SPR']:.3f} DPR={table[-1]['DPR']:.3f}")

    out = args.out or os.path.join(ROOT, "results", "spr_dpr.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump({"manifest": os.path.basename(path), "tts": tts_keys, "asv": asv_keys,
               "table": table}, open(out, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print("->", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
