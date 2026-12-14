"""a090 评测：按 VPC 的 trials 计算 **EER**（隐私）+ 按参考文本算 **MER**（效用）。

数据格式（匿名化 pipeline 的 formatted_data）：
    <data>/<dataset>_enrolls/{wav.scp,utt2spk,spk2utt}
    <data>/<dataset>_trials_f|m/{wav.scp,utt2spk,trials}
    <data>/<dataset>_enrolls_anon/...  (suffix 可配)

用法：
    /opt/e2e-a090-venv/bin/python tools/a090_eval_eer.py --mode asv
    /opt/e2e-a090-venv/bin/python tools/a090_eval_eer.py --mode asr
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = "/opt/e2e-repro"
sys.path.insert(0, ROOT)
ASV_DIR = "/opt/e2e/checkpoints/a090/asv_orig/exp/asv_orig"
WHISPER_PT = os.path.join(ROOT, "checkpoints/whisper/large-v3.pt")


def read_kaldi(path: Path) -> dict:
    d = {}
    if not path.exists():
        return d
    for line in path.read_text(encoding="utf-8").splitlines():
        p = line.strip().split(" ", 1)
        if len(p) == 2:
            d[p[0]] = p[1]
    return d


def cosine(a, b):
    import numpy as np

    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def compute_eer(scores, labels):
    """labels: 1=target, 0=non-target。返回 EER(%)。"""
    pairs = sorted(zip(scores, labels), key=lambda x: -x[0])
    P = sum(labels)
    N = len(labels) - P
    if P == 0 or N == 0:
        return float("nan")
    tp = fp = 0
    best = 1.0
    for _s, l in pairs:
        if l:
            tp += 1
        else:
            fp += 1
        tpr = tp / P
        fpr = fp / N
        best = min(best, abs(tpr - fpr))
    # 取 |tpr-fpr| 最小的两条之间的插值近似
    tp = fp = 0
    eer = 0.0
    for i, (_s, l) in enumerate(pairs):
        if l:
            tp += 1
        else:
            fp += 1
        tpr = tp / P
        fpr = fp / N
        if fpr >= tpr:
            eer = (tpr + fpr) / 2 * 100
            break
    return eer


def load_asv():
    from speechbrain.inference.speaker import EncoderClassifier

    return EncoderClassifier.from_hparams(source=ASV_DIR, savedir=ASV_DIR, run_opts={"device": "cpu"})


def embed(model, path):
    import torch

    from src.core.io import load_audio

    a = load_audio(str(path), sr=16000)
    with torch.no_grad():
        e = model.encode_batch(torch.from_numpy(a.wav).float().unsqueeze(0))
    return e.squeeze().cpu().numpy()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="/opt/e2e/third_party/results/vpc/formatted_data/ims_sttts")
    ap.add_argument("--dataset", default="libri_dev")
    ap.add_argument("--suffix", default="anon", choices=["anon", "orig"])
    ap.add_argument("--mode", default="asv", choices=["asv", "asr"])
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    data = Path(args.data_dir)
    suf = "_anon" if args.suffix == "anon" else ""

    if args.mode == "asv":
        asv = load_asv()
        for trials_name in ("trials_f", "trials_m"):
            enr_dir = data / f"{args.dataset}_enrolls{suf}"
            tr_dir = data / f"{args.dataset}_{trials_name}{suf}"
            if not tr_dir.exists():
                print(f"[skip] {tr_dir} 不存在")
                continue
            enr_utt2spk = read_kaldi(enr_dir / "utt2spk")
            enr_wav = read_kaldi(enr_dir / "wav.scp")
            spk2enr = {}
            for u, s in enr_utt2spk.items():
                spk2enr.setdefault(s, u)
            tr_wav = read_kaldi(tr_dir / "wav.scp")
            trials = []
            for line in (tr_dir / "trials").read_text().splitlines():
                p = line.split()
                if len(p) >= 3:
                    trials.append((p[0], p[1], int(p[2])))
            if args.limit:
                trials = trials[: args.limit]
            scores, labels = [], []
            skipped = 0
            for spk, utt, lab in trials:
                if spk not in spk2enr or utt not in tr_wav:
                    skipped += 1
                    continue
                try:
                    s = cosine(embed(asv, enr_wav[spk2enr[spk]]), embed(asv, tr_wav[utt]))
                except Exception as e:  # noqa: BLE001
                    skipped += 1
                    print(f"  [warn] {utt}: {type(e).__name__}: {e}")
                    continue
                scores.append(s)
                labels.append(lab)
            if scores:
                print(f"{args.dataset}/{trials_name}{suf}: n={len(scores)} skipped={skipped} "
                      f"EER={compute_eer(scores, labels):.2f}%")
            else:
                print(f"{args.dataset}/{trials_name}{suf}: 没有可用 trials（skipped={skipped}）")

    else:
        import whisper

        from src.core.metrics import wer as wer_fn

        w = whisper.load_model(WHISPER_PT, device="cpu")
        for trials_name in ("trials_f", "trials_m"):
            tr_dir = data / f"{args.dataset}_{trials_name}{suf}"
            ref_dir = data / f"{args.dataset}_{trials_name}"
            if not tr_dir.exists():
                continue
            texts = read_kaldi(ref_dir / "text")
            wav = read_kaldi(tr_dir / "wav.scp")
            vals = []
            for utt, path in list(wav.items())[: args.limit or None]:
                hyp = w.transcribe(str(path), language="en")["text"]
                vals.append(wer_fn(texts.get(utt, ""), hyp))
            if vals:
                print(f"{args.dataset}/{trials_name}{suf}: n={len(vals)} MER/WER={sum(vals)/len(vals):.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
