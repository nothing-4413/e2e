#!/usr/bin/env bash
# 在华为云 ECS（Ubuntu 22.04 / 8 vCPU / 15 GB / 无 GPU）上准备 a001 复现环境。
# 用法：bash /opt/e2e-repro/deploy/server_setup.sh
set -euo pipefail

ROOT=/opt/e2e-repro
VENV=/opt/e2e-venv
PIP="$VENV/bin/pip"

echo "[1/5] venv"
if [ ! -x "$VENV/bin/python" ]; then
  python3 -m venv "$VENV"
fi
$PIP install -q -U pip

echo "[2/5] torch (cpu)"
$PIP install -q torch==2.3.0 torchaudio==2.3.0 --index-url https://download.pytorch.org/whl/cpu

echo "[3/5] core requirements"
$PIP install -q -r "$ROOT/requirements/core.txt"

echo "[4/5] PESQ (Linux 可编译)"
$PIP install -q pesq

echo "[5/5] 校验"
$VENV/bin/python - <<'PY'
import torch, numpy, scipy, librosa, transformers
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
print("numpy", numpy.__version__, "scipy", scipy.__version__, "librosa", librosa.__version__)
print("transformers", transformers.__version__)
try:
    from pesq import pesq
    print("pesq OK")
except Exception as e:
    print("pesq FAIL", e)
PY
echo ENV_DONE
