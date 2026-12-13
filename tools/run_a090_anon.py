"""运行 a090 的匿名化 pipeline（先安装 ASR shim，再执行仓库的 run_anonymization.py）。

用法：
    /opt/e2e-a090-venv/bin/python tools/run_a090_anon.py --config anon_ims_sttts_vpc.yaml
"""
import os
import runpy
import sys

ROOT = "/opt/e2e-repro"
REPO = os.path.join(ROOT, "third_party", "speaker-anonymization")
sys.path.insert(0, ROOT)
sys.path.insert(0, REPO)
os.chdir(REPO)
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
# 15 GB 内存：让 glibc 及时把释放的堆还给系统，避免 whisper/Toucan 交替时 OOM
os.environ.setdefault("MALLOC_TRIM_THRESHOLD_", "100000000")
os.environ.setdefault("MALLOC_ARENA_MAX", "2")

import tools.a090_asr_shim as shim  # noqa: E402

shim.install()

argv = sys.argv[1:]
if "--config" not in argv:
    argv = ["--config", "anon_ims_sttts_vpc.yaml"] + argv
sys.argv = [os.path.join(REPO, "run_anonymization.py")] + argv
runpy.run_path(os.path.join(REPO, "run_anonymization.py"), run_name="__main__")
