# -*- coding: utf-8 -*-
"""MOS 客观代理（a009/a001 报告的 MOS 列）。DNSMOS P.835：MOS_SIG / MOS_BAK / MOS_OVL。"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

MODEL = os.path.join(ROOT, "checkpoints", "dnsmos", "sig_bak_ovr.onnx")
SR = 16000
LEN = 144160  # DNSMOS 官方输入长度：9.01 s @ 16 kHz


def _prep(wav):
    wav = np.asarray(wav, dtype=np.float32).reshape(-1)
    if len(wav) >= LEN:
        wav = wav[:LEN]
    else:
        wav = np.pad(wav, (0, LEN - len(wav)))
    # 官方实现直接喂 [-1,1] 的浮点波形；乘 32768 会把干净语音的 MOS_OVL 从 3.56 压到 2.58
    return wav.reshape(1, -1)


def load_session():
    import onnxruntime as ort
    return ort.InferenceSession(MODEL, providers=["CPUExecutionProvider"])


def score(sess, wav):
    inp = sess.get_inputs()[0].name
    out = sess.run(None, {inp: _prep(wav)})
    vals = np.asarray(out[0]).reshape(-1)
    if len(vals) == 3:
        return {"MOS_SIG": round(float(vals[0]), 3), "MOS_BAK": round(float(vals[1]), 3),
                "MOS_OVL": round(float(vals[2]), 3)}
    return {"MOS_OVL": round(float(vals[0]), 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav", nargs="*", default=[])
    ap.add_argument("--manifest", default="")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    if not os.path.exists(MODEL):
        print("缺 DNSMOS 模型：", MODEL)
        return 1
    sess = load_session()
    from src.core.io import load_audio, read_manifest

    results = {}
    if args.wav:
        for p in args.wav:
            a = load_audio(p, sr=16000)
            results[p] = score(sess, a.wav)
            print(p, results[p])
    if args.manifest:
        rows = read_manifest(os.path.join(ROOT, "data", "manifests", f"{args.manifest}.jsonl"))
        vals = []
        for r in rows:
            a = load_audio(os.path.join(ROOT, r["path"]), sr=16000)
            s = score(sess, a.wav)
            results[r["path"]] = s
            vals.append(s["MOS_OVL"])
        mean = float(np.mean(vals))
        print(f"{args.manifest}: n={len(vals)} MOS_OVL mean={mean:.3f}")
        results["_summary"] = {"n": len(vals), "MOS_OVL_mean": round(mean, 3)}
    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        json.dump(results, open(args.out, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
        print("->", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())