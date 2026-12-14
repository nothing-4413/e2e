# 队友验证与联合复现速查指南（a001 / a009 / a090）

> 本仓库只包含**代码、配置、数据划分 manifest、单测与文档**；大体积模型权重（~8 GB）与原始语料（~40 GB）不入 Git，需按下面步骤同步或下载。

---

## 1. 拉取代码与上游仓库

```bash
git clone https://github.com/nothing-4413/e2e.git e2e-vguard
cd e2e-vguard

# 按锁定 commit 拉取 3 个上游仓库（third_party/E2E-VGuard, Enkidu, speaker-anonymization）
python tasks.py upstream
# 下载 a090 的 IMS-Toucan 子模块（commit dab8fe9）
python tools/fetch_toucan.py
```

---

## 2. 安装 Python 环境（Linux Ubuntu 22.04 / Python 3.10）

三篇论文的依赖存在版本互斥（Coqui TTS 0.22 与 SpeechBrain/numpy 版本冲突），建议按服务器同样拆成 **3 个独立 venv**，避免依赖打架：

```bash
# 系统级工具
sudo apt-get update && sudo apt-get install -y ffmpeg espeak-ng libsndfile1 build-essential

# 1) 主环境（a001 + a009 评测/ASV/Whisper/PESQ）
python3.10 -m venv /opt/e2e-venv
/opt/e2e-venv/bin/pip install -r requirements/torch_cpu.txt   # 有 4090 GPU 改用 requirements/torch_cu121.txt
/opt/e2e-venv/bin/pip install -r requirements/core.txt pesq modelscope

# 2) a009 Coqui TTS 专用环境（6 个 TTS 克隆与微调）
python3.10 -m venv /opt/e2e-tts-venv
/opt/e2e-tts-venv/bin/pip install -r requirements/a009_tts.txt

# 3) a090 专用环境（ToucanTTS + VPC 评测 + 西英/中英混说）
python3.10 -m venv /opt/e2e-a090-venv
/opt/e2e-a090-venv/bin/pip install -r requirements/a090.txt
```

> **防坑提示**：`modelscope` 默认会把 `huggingface-hub` 升级到 2.x 导致 `transformers`/`speechbrain` 报错，安装后务必确保 `huggingface-hub==0.24.7`、`speechbrain==1.0.0`。

---

## 3. 准备权重与原始数据

- **最省事方式**：直接从项目共享网盘或测试服务器拷贝 `/opt/e2e/checkpoints` 与 `data/src/` 到本地对应目录，并建软链：
  ```bash
  ln -sfn /opt/e2e/checkpoints checkpoints
  ln -sfn /opt/e2e/checkpoints third_party/E2E-VGuard/checkpoints
  # a090 config 使用 root_dir: ..
  ln -sfn $(pwd)/third_party/speaker-anonymization/data    third_party/data
  ln -sfn /opt/e2e/checkpoints/a090                        third_party/models
  ```
- **或自行下载公开部分**（国内网络建议加 `HF_ENDPOINT=https://hf-mirror.com`）：
  - 权重校验：`python tools/check_weights.py`
  - 公开数据集：`tools/download_data.py`、`tools/fetch_arctic.py`、`tools/fetch_aishell.py`、`tools/fetch_vctk.py`、`tools/fetch_coqui_models.py`
  - 需授权/登录的数据（与仓库中已对齐的 manifest 一致）：
    - **CommonVoice 26.0 法语**（CC0，Mozilla Data Collective 免费注册同意协议）→ `tools/build_commonvoice_manifest.py`
    - **Bangor MIAMI**（TalkBank 免费学术账号）→ 上游 `data_preparation/prepare_miami.py`
    - **SEAME**（LDC2015S04 付费授权，可选）

---

## 4. 一键环境与代码自检（不含大模型，秒级完成）

```bash
# 1) 单元测试（默认跳过 slow 大模型测试，应全绿）
/opt/e2e-venv/bin/python -m pytest -q tests

# 2) 三篇论文环境/数据/权重全景体检
HF_HUB_OFFLINE=1 /opt/e2e-venv/bin/python tools/check_env.py
```

---

## 5. 三篇论文最小验证命令（单条/冒烟）

```bash
# a001（单条 500 步保护 + 指标；有 GPU 把 cpu 改为 cuda）
HF_HUB_OFFLINE=1 /opt/e2e-venv/bin/python tools/evaluate.py \
  --exp paper_table --manifest libritts_train100_80_20_full_test --limit 1 --device cpu --tag verify

# a009（5 ASV 阈值标定 + 真实 UFP 论文对齐流水线）
HF_HUB_OFFLINE=1 /opt/e2e-venv/bin/python tools/calibrate_asv_thresholds.py --pairs 180
bash deploy/run_a009_real_ufp.sh paper 40

# a090（组织 VPC Kaldi + 不变量校验 + B2 基线 + 两段式评测）
/opt/e2e-a090-venv/bin/python tools/build_a090_vpc_kaldi.py \
  --out third_party/data/vpc_data_fast --spks-per-gender 5 --enroll-utts 5 --max-common 5 --max-diverse 10
/opt/e2e-a090-venv/bin/python tools/a090_b2_baseline.py \
  --vpc-data third_party/data/vpc_data_fast --out-formatted third_party/results/vpc/formatted_data/b2
/opt/e2e-a090-venv/bin/python tools/run_a090_eval.py \
  --config deploy/a090_eval_vpc.yaml --step asv --eval-data-dir third_party/results/vpc/formatted_data/b2
```

更多详细排坑记录与实验设计口径见 [HANDOFF.md](HANDOFF.md)。
