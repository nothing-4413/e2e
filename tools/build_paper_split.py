"""按论文口径做 80/20 划分（a001 §4.1："each dataset randomly allocated 80% for training,
20% for testing; 若模型需要验证集，取训练集的 10%"）。

与 `tools/build_split.py` 的区别：
- build_split 是"按需抽样/定 split 标签"，用于快速实验；
- 本脚本是**论文协议**：对给定数据集的全部音频做一次**带种子的随机划分**，产出
  `<name>_{train,val,test}.jsonl` 三份，行内带 sha256/dur/sr/spk，可复现、可审计。

用法：
    python tools/build_paper_split.py --src data/src/LibriTTS/test-clean --name libritts_test_80_20
    python tools/build_paper_split.py --src data/src/arctic --name arctic_80_20
    python tools/build_paper_split.py --src data/src/data_thchs30/data --name thchs30_80_20
"""
from __future__ import annotations

import argparse
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.core.io import load_audio, manifest_sha256, sha256_file, write_manifest  # noqa: E402
from src.core.seeds import stable_seed  # noqa: E402

AUDIO_EXT = {".wav", ".flac", ".mp3", ".m4a", ".ogg"}


def speaker_of(path: str) -> str:
    base = os.path.splitext(os.path.basename(path))[0]
    for part in base.replace("-", "_").split("_"):
        digits = part[1:] if part.startswith("p") else part
        if digits.isdigit():
            return digits
    # THCHS30 的目录名就是说话人（如 D4 / A11）
    parent = os.path.basename(os.path.dirname(path))
    return parent if parent else base


def collect(src: str) -> list[str]:
    files = []
    for dp, _dn, fn in os.walk(src):
        for f in fn:
            if os.path.splitext(f)[1].lower() in AUDIO_EXT:
                files.append(os.path.join(dp, f))
    files.sort()
    return files


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--name", required=True, help="manifest 前缀")
    ap.add_argument("--seed", type=int, default=20251209)
    ap.add_argument("--train-ratio", type=float, default=0.8)
    ap.add_argument("--val-ratio", type=float, default=0.1, help="从训练集里再切出的验证集比例")
    ap.add_argument("--limit", type=int, default=0, help="只取前 N 条（调试用，非论文口径）")
    args = ap.parse_args()

    src = args.src if os.path.isabs(args.src) else os.path.join(ROOT, args.src)
    files = collect(src)
    if not files:
        print(f"no audio under {src}")
        return 1
    if args.limit:
        files = files[: args.limit]

    rows = []
    for p in files:
        a = load_audio(p, sr=None)
        rows.append({"path": os.path.relpath(p, ROOT).replace("\\", "/"),
                     "sha256": sha256_file(p), "dur": round(a.duration, 3),
                     "sr": a.sr, "spk": speaker_of(p)})

    rng = random.Random(stable_seed("paper_split", args.name, str(args.seed)))
    rng.shuffle(rows)
    n = len(rows)
    n_train = int(round(n * args.train_ratio))
    train, rest = rows[:n_train], rows[n_train:]
    n_val = int(round(n_train * args.val_ratio))
    val, train = train[:n_val], train[n_val:]
    for r in train:
        r["split"] = "train"
    for r in val:
        r["split"] = "val"
    for r in rest:
        r["split"] = "test"

    outdir = os.path.join(ROOT, "data", "manifests")
    for split, part in (("train", train), ("val", val), ("test", rest)):
        out = os.path.join(outdir, f"{args.name}_{split}.jsonl")
        write_manifest(out, part)
        print(f"{split:5s} {len(part):6d} rows -> {os.path.relpath(out, ROOT)}  sha256={manifest_sha256(out)[:12]}")
    print(f"\n总计 {n} 条：train {len(train)} / val {len(val)} / test {len(rest)}"
          f"（train={args.train_ratio:.0%}，val 取训练集的 {args.val_ratio:.0%}）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
