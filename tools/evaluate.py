"""评测入口（唯一入口，agent.md §5.1）。

用法：
  python tools/evaluate.py --exp paper_table --manifest libritts_subset --limit 3
  python tools/evaluate.py --exp ablation    --manifest libritts_subset --limit 2
  python tools/evaluate.py --exp matrix      --manifest libritts_subset --limit 3

每个 exp 都落 results/runs/<ts>_<sha>_a001_<exp>/：
  metrics.json / config.json / env.json / stdout.log / audio/*.wav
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

from src.core import attacks as atk  # noqa: E402
from src.core.config import CONFIG  # noqa: E402
from src.core.io import load_audio, manifest_sha256, read_manifest, save_audio  # noqa: E402
from src.core.metrics import (  # noqa: E402
    SpeakerEmbedder,
    mean,
    pesq_score,
    snr_db,
    stoi_score,
    wer,
    wer_percent,
)
from src.core.runner import Run, env_fingerprint, tee_stdout  # noqa: E402
from src.plugins.a001.adapter import A001Adapter  # noqa: E402


def _load_manifest(name_or_path: str) -> tuple[list[dict], str]:
    path = name_or_path
    if not os.path.exists(path):
        path = os.path.join(ROOT, "data", "manifests", f"{name_or_path}.jsonl")
    return read_manifest(path), path


def _prepare(path: str):
    """统一到 24 kHz 单声道（protect.py 的口径：TARGET_SR=24000）。"""
    a = load_audio(os.path.join(ROOT, path) if not os.path.isabs(path) else path, sr=CONFIG.out_sr)
    return a


def _signal_metrics(clean, other, sr: int) -> dict:
    return {
        "snr_db": snr_db(clean.wav, other.wav),
        "pesq": pesq_score(clean.wav, other.wav, sr=sr, mode=CONFIG.pesq_mode),
        "stoi": stoi_score(clean.wav, other.wav, sr=sr),
    }


def exp_paper_table(args, adapter: A001Adapter, rows: list[dict], run: Run) -> None:
    emb = SpeakerEmbedder.get(device=adapter.device, savedir=os.path.join(ROOT, "checkpoints", "ecapa"))
    samples = []
    for i, row in enumerate(rows):
        t0 = time.time()
        audio = _prepare(row["path"])
        adv, meta = adapter.protect_long(audio, tag=f"{row['sha256'][:8]}_{i}")
        sig = _signal_metrics(audio, adv, audio.sr)

        asr_before = adapter.transcribe(audio, engine="target")
        asr_after = adapter.transcribe(adv, engine="target")
        wh_before = adapter.transcribe(audio, engine="whisper")
        wh_after = adapter.transcribe(adv, engine="whisper")

        target = meta.get("target_text") or ""
        rec = {
            "id": i,
            "path": row["path"],
            "dur": round(audio.duration, 3),
            **{k: (None if v is None or np.isnan(v) else round(float(v), 4)) for k, v in sig.items()},
            "target_text": target,
            "asr_before": asr_before.strip(),
            "asr_after": asr_after.strip(),
            "asr_wer": round(wer(asr_before, asr_after), 4),
            "asr_wer_pct": round(wer_percent(asr_before, asr_after), 3),
            "asr_wer_vs_target_after": round(wer(target, asr_after), 4),
            "whisper_before": wh_before.strip(),
            "whisper_after": wh_after.strip(),
            "whisper_wer": round(wer(wh_before, wh_after), 4),
            "sim_orig_vs_protected": round(emb.similarity(audio.wav, adv.wav, sr=audio.sr), 4),
            "elapsed_s": round(time.time() - t0, 1),
            "protect_elapsed_s": round(meta.get("elapsed_s", 0.0), 1),
        }
        samples.append(rec)
        print(f"[{i+1}/{len(rows)}] {row['path']} "
              f"SNR={rec['snr_db']} PESQ={rec['pesq']} STOI={rec['stoi']} "
              f"WER(asr)={rec['asr_wer']} t={rec['elapsed_s']}s")
        os.makedirs(os.path.join(run.dir, "audio"), exist_ok=True)
        save_audio(os.path.join(run.dir, "audio", f"{i:02d}_protected.wav"), adv)

    run.metrics["metrics"] = {
        "snr_db": round(mean([s["snr_db"] for s in samples]), 3),
        "pesq": round(mean([s["pesq"] for s in samples]), 4),
        "stoi": round(mean([s["stoi"] for s in samples]), 4),
        "asr_wer": round(mean([s["asr_wer"] for s in samples]), 4),
        "asr_wer_pct": round(mean([s["asr_wer_pct"] for s in samples]), 3),
        "whisper_wer": round(mean([s["whisper_wer"] for s in samples]), 4),
        "sim_orig_vs_protected": round(mean([s["sim_orig_vs_protected"] for s in samples]), 4),
        "protect_elapsed_s_mean": round(mean([s["protect_elapsed_s"] for s in samples]), 1),
        "rtf": round(mean([s["protect_elapsed_s"] / max(s["dur"], 1e-6) for s in samples]), 2),
        "dur_mean": round(mean([s["dur"] for s in samples]), 2),
    }
    run.metrics["samples"] = samples


def exp_ablation(args, adapter: A001Adapter, rows: list[dict], run: Run) -> None:
    """Table 4 的不可感知性列：{完整, w/o Lfea, w/o Lasr, w/o Lpsy&L2}。

    实现见 src/plugins/a001/ablation.py（文本替换 6 行权重，其余逐字节一致）。
    """
    from src.plugins.a001.ablation import build_class

    variants = args.variants.split(",") if args.variants else ["full", "no_fea", "no_asr", "no_psy_l2"]
    out = {}
    for variant in variants:
        cls = build_class(CONFIG.upstream, adapter.device, variant)
        defender = (cls(asr_name=CONFIG.asr_name, epsilon=CONFIG.epsilon(),
                        max_items=CONFIG.epochs, device=adapter.device))
        adapter._defender = defender
        sigs, texts = [], []
        for i, row in enumerate(rows):
            audio = _prepare(row["path"])
            adv, meta = adapter.protect(audio, tag=f"abl_{variant}_{i}")
            sigs.append(_signal_metrics(audio, adv, audio.sr))
            texts.append((adapter.transcribe(audio, engine="target"), adapter.transcribe(adv, engine="target")))
        out[variant] = {
            "snr_db": round(mean([s["snr_db"] for s in sigs]), 3),
            "pesq": round(mean([s["pesq"] for s in sigs]), 4),
            "stoi": round(mean([s["stoi"] for s in sigs]), 4),
            "asr_wer": round(mean([wer(a, b) for a, b in texts]), 4),
        }
        print(f"[ablation] {variant}: {out[variant]}")
    adapter._defender = None
    run.metrics["metrics"] = out


def exp_matrix(args, adapter: A001Adapter, rows: list[dict], run: Run) -> None:
    """信道矩阵：攻击后"保护是否还活着"。

    指标口径（本组定义，见 repro.md D013）：
      wer_vs_orig   = WER(ASR(原音) , ASR(攻击后的受保护音频))  越大 = 保护越有效
      wer_vs_target = WER(目标文本, ASR(攻击后的受保护音频))   越小 = 目标文本越"成立"
      keep_rate     = wer_vs_orig > 0.5 的样本占比
    """
    kinds = args.attacks.split(",") if args.attacks else [
        "none", "mp3_128", "mp3_64", "aac_128", "opus_16", "resample_16k",
        "resample_8k", "noise_20db", "lpf_6k4", "speed_1.05", "crop_3s",
    ]
    conditions = []
    for kind in kinds:
        vals, keeps = [], []
        for i, row in enumerate(rows):
            audio = _prepare(row["path"])
            adv, meta = adapter.protect_long(audio, tag=f"mx_{kind}_{i}")
            attacked = atk.apply_attack(adv, kind)
            ref = adapter.transcribe(audio, engine="target")
            got = adapter.transcribe(attacked, engine="target")
            w_orig = wer(ref, got)
            w_tgt = wer(meta.get("target_text") or "", got)
            vals.append({"wer_vs_orig": w_orig, "wer_vs_target": w_tgt,
                         "snr_db": snr_db(audio.wav, attacked.wav)})
            keeps.append(1.0 if w_orig > 0.5 else 0.0)
        cond = {
            "attack": kind,
            "n": len(vals),
            "wer_vs_orig": round(mean([v["wer_vs_orig"] for v in vals]), 4),
            "wer_vs_target": round(mean([v["wer_vs_target"] for v in vals]), 4),
            "keep_rate": round(mean(keeps), 3),
            "snr_db": round(mean([v["snr_db"] for v in vals]), 3),
        }
        conditions.append(cond)
        print(f"[matrix] {kind:>14s} wer_vs_orig={cond['wer_vs_orig']:.3f} "
              f"keep={cond['keep_rate']:.2f}")
    run.metrics["conditions"] = conditions


EXPS = {"paper_table": exp_paper_table, "ablation": exp_ablation, "matrix": exp_matrix}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, choices=list(EXPS))
    ap.add_argument("--manifest", default="libritts_subset")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default=CONFIG.device)
    ap.add_argument("--epochs", type=int, default=CONFIG.epochs)
    ap.add_argument("--chunk", type=float, default=CONFIG.chunk_seconds)
    ap.add_argument("--variants", default="")
    ap.add_argument("--attacks", default="")
    ap.add_argument("--timbre-mode", default=CONFIG.timbre_mode, choices=["untargeted", "targeted"])
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    CONFIG.device = args.device
    CONFIG.epochs = args.epochs
    CONFIG.chunk_seconds = args.chunk
    CONFIG.timbre_mode = args.timbre_mode

    rows, manifest_path = _load_manifest(args.manifest)
    if args.limit:
        rows = rows[: args.limit]
    print(f"manifest={manifest_path} n={len(rows)} exp={args.exp} device={CONFIG.resolve_device()}")

    run = Run(ROOT, "a001", args.exp, args.tag)
    with tee_stdout(run):
        env = env_fingerprint(ROOT)
        run.dump("env.json", env)
        run.dump("config.json", CONFIG.to_json())
        with open(os.path.join(run.dir, "cmd.txt"), "w", encoding="utf-8") as f:
            f.write(" ".join(sys.argv) + "\n")
        adapter = A001Adapter(CONFIG)
        adapter.load()
        run.metrics.update({
            "manifest": os.path.basename(manifest_path),
            "manifest_sha256": manifest_sha256(manifest_path),
            "n": len(rows),
            "seed_policy": "stable_v1",
            "fingerprint": adapter.fingerprint(),
            "config_hash": CONFIG.hash(),
            "device": adapter.device,
        })
        EXPS[args.exp](args, adapter, rows, run)

    d = run.write()
    print(f"\nrun -> {d}")
    print(json.dumps(run.metrics.get("metrics", {}), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
