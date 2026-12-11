#!/usr/bin/env bash
# 按论文口径拉全 a001 需要的数据集（Linux 服务器侧）：
#   LibriTTS train-clean-100 / test-clean / dev-clean、CMU ARCTIC 6 说话人、THCHS30
# 用法：bash /opt/e2e-repro/deploy/server_data.sh
set -uo pipefail
ROOT=/opt/e2e-repro
cd "$ROOT"
PY=/opt/e2e-venv/bin/python
[ -x "$PY" ] || PY=python3

echo "[1/3] LibriTTS（train-clean-100 + test-clean + dev-clean）"
$PY tools/download_data.py --only libritts_train100,libritts_test,libritts_dev 2>&1 | tail -3

echo "[2/3] THCHS30"
$PY tools/download_data.py --only thchs30 2>&1 | tail -3

echo "[3/3] CMU ARCTIC 6 说话人"
$PY tools/fetch_arctic.py 2>&1 | tail -3

echo "[extract] LibriTTS"
mkdir -p data/src
for f in data/src/libritts_train_clean_100.tar.gz data/src/libritts_test_clean.tar.gz data/src/libritts_dev_clean.tar.gz data/src/data_thchs30.tgz; do
  if [ -f "$f" ]; then
    echo "  tar -xf $f"
    tar -xf "$f" -C data/src
    rm -f "$f"
  fi
done
echo "[done] 数据目录："
du -sh data/src/* 2>/dev/null | head -10
echo DATA_DONE
