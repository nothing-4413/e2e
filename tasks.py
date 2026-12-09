"""鍞竴鍛戒护鍏ュ彛锛圵indows 鏃?make 鏃剁敤瀹冿紱Makefile 鍙槸钖勫皝瑁咃級銆?
    python tasks.py setup            # 瑁呬緷璧?+ 寤?junction + 鎷夋潈閲?    python tasks.py pull-weights     # 鍙媺鏉冮噸骞舵牎楠?sha256
    python tasks.py demo             # 鍗曟潯鍐掔儫锛氫繚鎶?-> 鎸囨爣
    python tasks.py eval EXP=paper_table LIMIT=3
    python tasks.py matrix           # 淇￠亾鐭╅樀锛堝姞鍒嗛」 L2锛?    python tasks.py serve            # 璧?FastAPI + 鍓嶇
    python tasks.py test             # 鍗曟祴
    python tasks.py parity           # 涓庡喕缁撳熀绾挎瘮瀹瑰樊
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
PY = os.path.join(ROOT, ".py310", "python.exe")
PROXY = os.environ.get("HTTP_PROXY", "http://127.0.0.1:7890")


def run(cmd: list[str], **kw) -> int:
    print("+", " ".join(cmd))
    return subprocess.call(cmd, cwd=ROOT, **kw)


def ensure_python() -> str:
    if not os.path.exists(PY):
        print(
            "缂哄皯 .py310锛圥ython 3.10 宓屽叆寮忓彂琛岀増锛夈€俓n"
            "  1) python tools/fetch.py https://www.python.org/ftp/python/3.10.11/python-3.10.11-embed-amd64.zip tools/bin/py310-embed.zip\n"
            "  2) 瑙ｅ帇鍒?.py310/锛屾妸 python310._pth 鏀规垚: python310.zip / . / Lib\\site-packages / import site\n"
            "  3) python tools/fetch.py <pip wheel> tools/bin/pip.whl 鍚庤В鍘嬭繘 .py310/Lib/site-packages\n"
        )
        sys.exit(2)
    return PY


def cmd_upstream(_args) -> int:
    """鎷夊彇瀹樻柟瀹炵幇鍒?third_party/E2E-VGuard 骞?pin 鍒板浐瀹?commit銆?""
    import subprocess as sp

    dst = os.path.join(ROOT, "third_party", "E2E-VGuard")
    commit = "f303c1d74d0a0309e397b720baf3b22458d97268"
    if os.path.isdir(os.path.join(dst, ".git")):
        print(f"upstream exists: {dst}")
        return 0
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    git = ["git", "-c", f"http.sslBackend=openssl",
           "-c", f"http.proxy={PROXY}", "-c", f"https.proxy={PROXY}"]
    rc = run(git + ["clone", "https://github.com/wxzyd123/E2E-VGuard.git", dst])
    if rc != 0:
        return rc
    return run(git + ["-C", dst, "checkout", commit])


def cmd_setup(args) -> int:
    py = ensure_python()
    run([py, "-m", "pip", "install", "--proxy", PROXY, "-r", "requirements/core.txt"])
    run([py, "-m", "pip", "install", "--proxy", PROXY,
         "-r", "requirements/torch_cu121.txt", "--index-url", "https://download.pytorch.org/whl/cu121"])
    run([py, "-c", "import torch;print('torch',torch.__version__,'cuda',torch.cuda.is_available())"])
    cmd_upstream(args)
    cmd_link(args)
    cmd_pull_weights(args)
    return 0


def cmd_link(_args) -> int:
    """鍦?third_party/E2E-VGuard 涓嬪缓 checkpoints junction锛堜笂娓哥敤鐩稿璺緞璇绘潈閲嶏級銆?""
    target = os.path.join(ROOT, "third_party", "E2E-VGuard", "checkpoints")
    if os.path.exists(target):
        print(f"junction exists: {target}")
        return 0
    src = os.path.join(ROOT, "checkpoints")
    os.makedirs(src, exist_ok=True)
    if os.name == "nt":
        return run(["cmd", "/c", "mklink", "/J", target, src])
    return run(["ln", "-s", src, target])


def cmd_pull_weights(_args) -> int:
    ensure_python()
    rc = run([PY, "tools/download_weights.py"])
    if rc != 0:
        return rc
    vits = os.path.join(ROOT, "checkpoints", "VITS", "pretrained_ljs.pth")
    if not os.path.exists(vits):
        os.makedirs(os.path.dirname(vits), exist_ok=True)
        rc = run([PY, "tools/fetch.py",
                  "https://drive.usercontent.google.com/download?id=1q86w74Ygw2hNzYP9cWkeClGT5X25PvBT&export=download&confirm=t",
                  vits])
        if rc != 0:
            return rc
    run([PY, "tools/patch_styletts2_config.py"])
    return run([PY, "tools/check_weights.py"])


def cmd_demo(args) -> int:
    ensure_python()
    return run([PY, "tools/demo.py", *args.rest])


def cmd_eval(args) -> int:
    ensure_python()
    argv = [PY, "tools/evaluate.py", "--exp", args.exp, "--manifest", args.manifest]
    if args.limit:
        argv += ["--limit", str(args.limit)]
    if args.device:
        argv += ["--device", args.device]
    if args.epochs:
        argv += ["--epochs", str(args.epochs)]
    if args.chunk is not None:
        argv += ["--chunk", str(args.chunk)]
    if args.tag:
        argv += ["--tag", args.tag]
    return run(argv)


def cmd_matrix(args) -> int:
    ensure_python()
    return run([PY, "tools/evaluate.py", "--exp", "matrix", "--manifest", args.manifest,
                "--limit", str(args.limit or 3), "--chunk", str(args.chunk if args.chunk is not None else 0),
                "--tag", args.tag or "bonus"])


def cmd_ablation(args) -> int:
    ensure_python()
    return run([PY, "tools/evaluate.py", "--exp", "ablation", "--manifest", args.manifest,
                "--limit", str(args.limit or 2)])


def cmd_serve(args) -> int:
    ensure_python()
    return run([PY, "-m", "uvicorn", "app.backend.main:app", "--host", args.host,
                "--port", str(args.port)])


def cmd_test(_args) -> int:
    ensure_python()
    return run([PY, "-m", "pytest", "-q", "tests"])


def cmd_parity(args) -> int:
    ensure_python()
    return run([PY, "tools/parity_check.py", "--baseline", args.baseline or "results/baseline/a001.json"])


def cmd_freeze(args) -> int:
    ensure_python()
    return run([PY, "tools/freeze_baseline.py", "--run", args.run, "--out",
                args.out or "results/baseline/a001.json"])


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    for name, fn in [
        ("setup", cmd_setup), ("upstream", cmd_upstream), ("link", cmd_link), ("pull-weights", cmd_pull_weights),
        ("demo", cmd_demo), ("eval", cmd_eval), ("matrix", cmd_matrix),
        ("ablation", cmd_ablation), ("serve", cmd_serve), ("test", cmd_test),
        ("parity", cmd_parity), ("freeze", cmd_freeze),
    ]:
        p = sub.add_parser(name)
        p.set_defaults(func=fn)
        p.add_argument("rest", nargs="*")
        p.add_argument("--exp", default="paper_table")
        p.add_argument("--manifest", default="libritts_subset")
        p.add_argument("--limit", type=int, default=0)
        p.add_argument("--device", default="")
        p.add_argument("--epochs", type=int, default=0)
        p.add_argument("--chunk", type=float, default=None)
        p.add_argument("--tag", default="")
        p.add_argument("--host", default="0.0.0.0")
        p.add_argument("--port", type=int, default=8000)
        p.add_argument("--baseline", default="")
        p.add_argument("--run", default="")
        p.add_argument("--out", default="")

    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())

