"""与冻结基线比容差（agent.md §5.6）。超差即失败，不允许改基线文件。

python tools/parity_check.py --baseline results/baseline/a001.json [--run results/runs/xxx]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

TOL = {  # 指标 -> (绝对容差, 方向)
    "snr_db": (0.3, "abs"),
    "pesq": (0.05, "abs"),
    "stoi": (0.05, "abs"),
    "asr_wer": (0.02, "abs"),
    "keep_rate": (0.05, "abs"),
}


def latest_run(slug: str = "a001") -> str | None:
    base = os.path.join(ROOT, "results", "runs")
    if not os.path.isdir(base):
        return None
    cands = sorted(d for d in os.listdir(base) if slug in d)
    return os.path.join(base, cands[-1]) if cands else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", default="results/baseline/a001.json")
    ap.add_argument("--run", default="")
    args = ap.parse_args()

    bpath = args.baseline if os.path.isabs(args.baseline) else os.path.join(ROOT, args.baseline)
    if not os.path.exists(bpath):
        print(f"no baseline at {bpath}; 先跑 make freeze")
        return 2
    base = json.load(open(bpath, encoding="utf-8"))

    run_dir = args.run or latest_run()
    if not run_dir or not os.path.exists(os.path.join(run_dir, "metrics.json")):
        print("no run to compare")
        return 2
    cur = json.load(open(os.path.join(run_dir, "metrics.json"), encoding="utf-8"))

    if cur.get("manifest_sha256") != base.get("manifest_sha256"):
        print(f"[WARN] manifest 不同: {cur.get('manifest_sha256')} vs {base.get('manifest_sha256')}")

    bad = 0
    for k, (tol, _) in TOL.items():
        b = (base.get("metrics") or {}).get(k)
        c = (cur.get("metrics") or {}).get(k)
        if b is None or c is None:
            continue
        ok = abs(float(c) - float(b)) <= tol
        print(f"{'OK  ' if ok else 'FAIL'} {k:12s} base={b} cur={c} |Δ|={abs(float(c)-float(b)):.4f} tol={tol}")
        bad += 0 if ok else 1
    print(f"\n{'PARITY OK' if bad == 0 else f'{bad} metric(s) out of tolerance'}  ({os.path.relpath(run_dir, ROOT)})")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
