# 三篇语音隐私保护 / 反克隆论文复现平台（a001 · a009 · a090）

> **课程**：语音识别与合成 · 大作业（开源三篇：**a001 / a009 / a090**）
> **仓库**：`https://github.com/nothing-4413/e2e`
> **核心原则**：三个官方上游仓库（`third_party/{E2E-VGuard, Enkidu, speaker-anonymization}`）**零源码侵改**，所有兼容垫片、CUDA/CPU 提速补丁、OOM 防护与统一评测接口均位于 `src/` 与 `tools/` 外层。
>
> 📌 **快速导航**：
> **[全流程复现与加分项深度讲解手册 (`docs/FULL_REPRODUCTION_AND_BONUS_GUIDE.md`)](docs/FULL_REPRODUCTION_AND_BONUS_GUIDE.md)** ｜ **[最终复现结果汇总 (`RESULTS.md`)](RESULTS.md)** ｜ **[+15 分加分项闭环 (`docs/bonus/README.md`)](docs/bonus/README.md)** ｜ **[模型权重百度网盘（提取码 `xsnq`）](#52-下载并校验三篇论文模型权重)** ｜ [整体进度总览](#2-整体进度记录) ｜ [代码位置地图](#3-代码位置与仓库架构地图) ｜ [环境与前提](#4-运行前提与虚拟环境搭建) ｜ [一键下载权重与数据](#5-下载上游仓库权重与数据集) ｜ [三篇论文运行命令](#7-三篇论文使用方式与完整复现命令) ｜ [Web 演示](#74-web-交互演示与单条体验) ｜ [排坑指南](#9-常见问题排坑与实验边界)
> 📄 延伸文档：[`docs/FULL_REPRODUCTION_AND_BONUS_GUIDE.md`](docs/FULL_REPRODUCTION_AND_BONUS_GUIDE.md)（一站式方法/结果/加分项与答辩 Q&A） ｜ [`RESULTS.md`](RESULTS.md)（三篇最终实测数据表） ｜ [`docs/bonus/README.md`](docs/bonus/README.md)（L1→L4 加分项全量实测） ｜ [`PROGRESS.md`](PROGRESS.md)（完整进度历程） ｜ [`docs/TEAMMATE_VERIFY.md`](docs/TEAMMATE_VERIFY.md)（队友 5 步快速验证） ｜ [`docs/HANDOFF.md`](docs/HANDOFF.md)（完整服务器交接）

---

## 目录

- [1. 项目简介与三篇论文对比](#1-项目简介与三篇论文对比)
- [2. 整体进度记录](#2-整体进度记录)
- [3. 代码位置与仓库架构地图](#3-代码位置与仓库架构地图)
- [4. 运行前提与虚拟环境搭建](#4-运行前提与虚拟环境搭建)
- [5. 下载上游仓库、权重与数据集](#5-下载上游仓库权重与数据集)
- [6. 环境体检与 CPU 冒烟验证](#6-环境体检与-cpu-冒烟验证)
- [7. 三篇论文使用方式与完整复现命令](#7-三篇论文使用方式与完整复现命令)
- [8. 多人协作与共享服务器规范](#8-多人协作与共享服务器规范)
- [9. 常见问题排坑与实验边界](#9-常见问题排坑与实验边界)
- [10. 参考文献](#10-参考文献)

---

## 1. 项目简介与三篇论文对比

本仓库在一个统一工程框架内复现三篇最新的**主动语音隐私保护 / 语音匿名化**论文，支持命令行批量评测、断点续跑、多卡分片合并与 FastAPI Web 交互演示：

| 维度 | **a001 · E2E-VGuard** | **a009 · Enkidu** | **a090 · CS Voice Anonymization** |
| :--- | :--- | :--- | :--- |
| **出处** | NeurIPS 2025 ([arXiv:2511.07099](https://arxiv.org/abs/2511.07099)) | ACM MM 2025 ([arXiv:2507.12932](https://arxiv.org/abs/2507.12932)) | Interspeech 2025 (`meyer25_interspeech`) |
| **保护机制** | 免训练，逐条音频做 **500 步波形域对抗优化**（同时反传 6 特征编码器 + Wav2Vec2 + 心理声学掩蔽） | 单说话人 70 条训**通用频域扰动 UFP**，推理期直接叠加到新音频上 | 级联重合成：**ASR → GAN 伪声纹 → 多语种 TTS（GANmulti）**，对照纯信号处理 **B2（McAdams）** |
| **实时性** | 慢（逐条反传，不可实时） | **极速实时**（CPU 实测 `RTC < 0.001`） | 离线/准实时（需两段式加载防 OOM） |
| **算力需求** | **强依赖 GPU**（单条 CPU ~12 min，V100 3 进程并发 ~65 s/条） | **纯 CPU 即可全量完成**（全套约 2 小时） | **纯 CPU 可跑平衡集**；V100 上约 3.5 小时可扫完全量 29,735 条 |
| **评测核心指标** | SNR / PESQ / STOI / DNSMOS / Wav2Vec2 & Whisper WER / ECAPA SIM / GSV 克隆 / 11 信道矩阵 | 6 TTS × 5 ASV SPR/DPR / SECS / STOI / SNR / WER / CER / DNSMOS / RTC | ASV EER（`OO / OA / AA` 男女分测）+ Whisper WER / CER / MER（单语与码转换） |

---

## 2. 整体进度记录

> 最近同步：**2026-12-17 18:15 (GMT+8)** ｜ 目标答辩：**2026-12-22**
> 🎉 **三篇论文全量复现 + +15 分加分项（L1→L4，BX-0~BX-7）+ 百度网盘离线模型权重包已全部完成！**
> 完整实测数据表见 **[`RESULTS.md`](RESULTS.md)**，加分项总报告见 **[`docs/bonus/README.md`](docs/bonus/README.md)**，原始结构化产物与试听音频已归档至 **[`results/repro_final/`](results/repro_final/)**、**[`results/bonus/`](results/bonus/)** 与 **[`results/demo_samples/a090/`](results/demo_samples/a090/)**（详见 [`PROGRESS.md`](PROGRESS.md)）。

| 论文 / 模块 | 前提与单测 | 最终复现成果摘要 | 原始结果目录 | 状态 |
| :--- | :---: | :--- | :--- | :---: |
| **a001 · E2E-VGuard** | ✅ | LibriTTS **`n = 973`（243/243 = 100% 说话人全覆盖，SNR `17.41±0.14 dB`，WER `95.02%`，DNSMOS OVL `3.565→2.575`）** + Table 4 四变体消融(`n=50`) + ARCTIC(`60/60`) + THCHS-30(`100/100`) + 11 信道矩阵(`n=50`) + GSV v2 真实克隆(`n=20`) | [`results/repro_final/a001/`](results/repro_final/a001/) | **✅ 100% 完成** |
| **a009 · Enkidu** | ✅ | 英文全量（ECAPA `100%` 拒绝，`RTC=0.000773` + 6 TTS × 5 ASV 30 格 SPR/DPR + Table 4）+ 法语 CommonVoice + 中文 AISHELL-1 及 **RMS 等响度消融**（`nl=0.056` 使中文 CER 由 `105.7%` 降至 `23.82%`） | [`results/repro_final/a009/`](results/repro_final/a009/) | **✅ 100% 完成** |
| **a090 · CS Anon** | ✅ | **4 大全量基准共 29,735 条全部完成**（`libri_test` 3,519 + `vctk_test` 12,471 + `Bangor MIAMI` 7,524 + `BAAI/CS-Dialogue` 6,221，GANmulti OA-EER **50–54%** 且在 VCTK / MIAMI / CS-Dialogue 效用全面优于 B2）+ `GANmono` 单语崩塌消融 + 6 条试听样音 | [`results/repro_final/a090_full/`](results/repro_final/a090_full/)<br>[`results/demo_samples/a090/`](results/demo_samples/a090/) | **✅ 100% 完成** |
| **+15 分加分项 (L1→L4)** | ✅ (49/49) | **BX-0~BX-7 全闭环**：4 组失效案例库 + 三篇×12 信道剪刀差矩阵 + 冷启动/跨 ASR 失配 + 频带/静音暴露 & Oracle 误差拆解 + 双路改进 **`Enkidu-Plus`**（静音泄露 `-21.57 dB`，`sg_denoise` 存活 `47.7%→99.9%`，`opus_8/8k` 100% 拒识）& **`CS-Guard-Anon`**（`CSP` 清零砍半 `8%→4%`，100% ASV 拒识） | [`results/bonus/`](results/bonus/)<br>[`docs/bonus/README.md`](docs/bonus/README.md) | **✅ 100% 完成** |

**关键工程进展亮点**：
- **a001 V100 无损提速 2×**：在 [`src/plugins/a001/compat.py`](src/plugins/a001/compat.py) 修复了 `onnx2torch` 转换 `campplus.onnx` 时每步触发数百次 GPU→CPU 同步的瓶颈（`max_abs_diff = 0.00e+00` 逐位一致），配合单卡 3 进程并发，V100 利用率由 **25% → 98–99%**。
- **a001 说话人全覆盖清单**：新增 [`data/manifests/libritts_train100_80_20_full_interleaved.jsonl`](data/manifests/libritts_train100_80_20_full_interleaved.jsonl)，将 6,647 条测试集按 **243 位说话人轮询交错**，确保前 `N=1,000` 条即 100% 覆盖全部测试说话人。
- **a090 CUDA/FP16 适配与全量配置**：解除 [`tools/a090_precompute_asr.py`](tools/a090_precompute_asr.py) 的 CPU 硬编码并在 [`tools/a090_asr_shim.py`](tools/a090_asr_shim.py) 自动开启 CUDA FP16，新增 10 份全量配置 [`deploy/a090_full_*.yaml`](deploy/)。

---

## 3. 代码位置与仓库架构地图

### 3.1 目录总览

```text
e2e-vguard/
├─ tasks.py                          # 统一任务入口（setup / upstream / pull-weights / demo / eval / serve / test）
├─ README.md                         # 本指南（架构、安装、下载、运行全手册）
├─ PROGRESS.md                       # 三篇论文实时复现进度与 GPU 排期表
├─ src/
│  ├─ core/                          # 公共核心层：config / io / seeds / metrics / asv(5后端) / attacks(11信道) / runner
│  └─ plugins/
│     ├─ a001/                       # E2E-VGuard：adapter.py / compat.py(无损加速+垫片) / ablation.py / shims/
│     ├─ a009/                       # Enkidu：adapter.py / paper_align.py(Alg.1&2 对齐模式)
│     └─ a090/                       # CS Anon：adapter.py / engine.py / bootstrap.py
├─ tools/                            # 全部 CLI 工具脚本（数据下载、Kaldi 构建、评测、克隆、标定、分片合并）
├─ deploy/                           # Linux 建环脚本、a009 一键脚本、a090 快速/全量 YAML（25 份）
├─ requirements/                     # 精确版本锁：core / gsv / torch_cpu / torch_cu121 / a009_tts / a090
├─ data/manifests/                   # 锁定数据集划分清单（.jsonl，含 path / sha256 / dur / speaker）
├─ app/                              # Web 交互演示：backend/main.py (FastAPI) + frontend/index.html
├─ papers/{a001,a009,a090}/          # 论文精读卡片（card.md）与复现对齐记录（repro.md）
├─ docs/                             # TEAMMATE_VERIFY.md / HANDOFF.md / deploy.md / datasets.md / api.md
├─ tests/                            # 34 项单元与回归快测（不加载大模型，秒级执行）
├─ checkpoints/                      # [gitignore] 模型权重目录（通过脚本下载）
├─ data/src/                         # [gitignore] 原始音频语料目录（通过脚本下载）
└─ third_party/                      # [gitignore] 官方上游仓库（由 tasks.py upstream 拉取，严禁修改）
```

### 3.2 按需求快速找代码（核心文件索引）

| 我想做什么 | 对应文件位置 |
| :--- | :--- |
| 查看/修改全局路径、采样率、超参、`HF_HOME` | [`src/core/config.py`](src/core/config.py) |
| 查看 SNR / PESQ / STOI / WER / ECAPA / 5 ASV / 11 信道攻击实现 | [`src/core/metrics.py`](src/core/metrics.py)、[`src/core/asv.py`](src/core/asv.py)、[`src/core/attacks.py`](src/core/attacks.py) |
| **a001** 主保护适配器、上游兼容垫片、`CPU-SHAPE` 提速与 Table 4 消融 | [`src/plugins/a001/adapter.py`](src/plugins/a001/adapter.py)、[`src/plugins/a001/compat.py`](src/plugins/a001/compat.py)、[`src/plugins/a001/ablation.py`](src/plugins/a001/ablation.py) |
| **a001** 批量评测 / 消融 / 11 信道矩阵 / GSV 克隆 / GPU 分片合并 | [`tools/evaluate.py`](tools/evaluate.py)、[`tools/clone_tts.py`](tools/clone_tts.py)、[`tools/gsv_backend.py`](tools/gsv_backend.py)、[`tools/merge_a001_shards.py`](tools/merge_a001_shards.py) |
| **a009** 论文对齐算法、真实 UFP 评测、6 TTS 微调与克隆、SPR/DPR、ASV 标定 | [`src/plugins/a009/paper_align.py`](src/plugins/a009/paper_align.py)、[`tools/evaluate_a009.py`](tools/evaluate_a009.py)、[`tools/tts_finetune.py`](tools/tts_finetune.py)、[`tools/tts_clone.py`](tools/tts_clone.py)、[`tools/spr_dpr.py`](tools/spr_dpr.py)、[`tools/calibrate_asv_thresholds.py`](tools/calibrate_asv_thresholds.py) |
| **a090** Whisper 本地 shim（CUDA+FP16）、两段式匿名化、B2 基线、官方评测与 Kaldi 构建 | [`tools/a090_asr_shim.py`](tools/a090_asr_shim.py)、[`tools/a090_precompute_asr.py`](tools/a090_precompute_asr.py)、[`tools/run_a090_anon.py`](tools/run_a090_anon.py)、[`tools/a090_b2_baseline.py`](tools/a090_b2_baseline.py)、[`tools/run_a090_eval.py`](tools/run_a090_eval.py)、[`tools/build_a090_vpc_kaldi.py`](tools/build_a090_vpc_kaldi.py)、[`tools/build_a090_csdialogue_kaldi.py`](tools/build_a090_csdialogue_kaldi.py) |
| DNSMOS P.835 语音自然度打分 | [`tools/mos_proxy.py`](tools/mos_proxy.py) |
| Web 交互前后端（支持切换 a001/a009/a090） | [`app/backend/main.py`](app/backend/main.py)、[`app/frontend/index.html`](app/frontend/index.html) |

---

## 4. 运行前提与虚拟环境搭建

### 4.1 硬件与操作系统前提

| 项目 | 最低配置（跑通单测 / a009 全量 / a090 平衡集 / a001 抽样） | 推荐配置（跑 a001 大规模 + a090 全量 29,735 条） |
| :--- | :--- | :--- |
| **操作系统** | Ubuntu 22.04 LTS（Linux 完整支持 PESQ 编译与多 venv）；Windows 仅建议用于演示与单测 | Ubuntu 22.04 LTS + NVIDIA Driver ≥ 535（CUDA 12.1） |
| **CPU / 内存** | 8 vCPU / **15 GB RAM**（需遵循两段式加载防 OOM） | 16–32 vCPU / 64–128 GB RAM |
| **GPU** | 无 GPU 可跑 a009 全量与 a090 平衡集 | **NVIDIA Tesla V100 16GB / RTX 4090 24GB** |
| **磁盘空间** | ≥ 80 GB（权重 ~8 GB + 公开语料 ~40 GB + 输出） | ≥ 120 GB |

### 4.2 安装系统级依赖（Ubuntu 22.04）

```bash
sudo apt-get update
sudo apt-get install -y git python3.10 python3.10-venv python3.10-dev build-essential \
  ffmpeg libsndfile1 espeak-ng rsync curl unzip
```

### 4.3 为什么需要 3 套独立虚拟环境？

三篇论文的上游依赖存在硬冲突（例如 Coqui TTS `0.22` 强依赖旧版 `transformers`/`numpy`，而 `a090` 依赖 `speechbrain==1.0.0` + `espnet`），因此必须拆分为 **3 个独立 Python 3.10 venv**：

```bash
git clone https://github.com/nothing-4413/e2e.git e2e-vguard
cd e2e-vguard

# 国内建议统一配置镜像源（可选）
export PIP_INDEX_URL="https://pypi.tuna.tsinghua.edu.cn/simple"
export HF_ENDPOINT="https://hf-mirror.com"
```

#### ① 主环境（用于 a001、a009 保护/ASV/指标、Web 服务与单测）

**CPU 版（`/opt/e2e-venv` 或 `.venv`）**：
```bash
python3.10 -m venv /opt/e2e-venv
/opt/e2e-venv/bin/pip install -U pip "setuptools==75.6.0" wheel cython
/opt/e2e-venv/bin/pip install -r requirements/torch_cpu.txt \
  --index-url https://download.pytorch.org/whl/cpu
/opt/e2e-venv/bin/pip install -r requirements/core.txt -r requirements/gsv.txt \
  speechbrain==1.0.0 onnxruntime modelscope
# pesq 与 openai-whisper 需关闭构建隔离（避免新版 setuptools 缺 pkg_resources）
/opt/e2e-venv/bin/pip install --no-build-isolation pesq openai-whisper
```

**GPU CUDA 12.1 版（`/opt/e2e-gpu-venv`，用于 V100 / 4090）**：
```bash
python3.10 -m venv /opt/e2e-gpu-venv
/opt/e2e-gpu-venv/bin/pip install -U pip "setuptools==75.6.0" wheel cython
/opt/e2e-gpu-venv/bin/pip install torch==2.3.1 torchaudio==2.3.1
# 用约束文件锁定 torch/numpy/transformers 版本，防止被次级依赖覆盖
printf "torch==2.3.1\ntorchaudio==2.3.1\nnumpy==1.23.5\ntransformers==4.44.2\n" > /tmp/c.txt
grep -vi "whisper" requirements/core.txt > /tmp/core_nw.txt
/opt/e2e-gpu-venv/bin/pip install -c /tmp/c.txt -r /tmp/core_nw.txt -r requirements/gsv.txt \
  speechbrain==1.0.0 onnxruntime pystoi librosa soundfile scipy jiwer tiktoken numba more-itertools
/opt/e2e-gpu-venv/bin/pip install --no-build-isolation -c /tmp/c.txt pesq openai-whisper
/opt/e2e-gpu-venv/bin/python -c "import torch; assert torch.cuda.is_available(); print('GPU OK:', torch.cuda.get_device_name(0))"
```

#### ② a009 TTS 专用环境（`/opt/e2e-tts-venv`，Coqui TTS 0.22.0）
```bash
python3.10 -m venv /opt/e2e-tts-venv
/opt/e2e-tts-venv/bin/pip install -U pip "setuptools==75.6.0" wheel
/opt/e2e-tts-venv/bin/pip install -r requirements/torch_cpu.txt --index-url https://download.pytorch.org/whl/cpu
/opt/e2e-tts-venv/bin/pip install -r requirements/a009_tts.txt
```

#### ③ a090 专用环境（`/opt/e2e-a090-venv`，SpeechBrain + ESPnet + Toucan）
```bash
python3.10 -m venv /opt/e2e-a090-venv
/opt/e2e-a090-venv/bin/pip install -U pip "setuptools==75.6.0" wheel
# GPU 机把下面这行换成: pip install torch==2.3.1 torchaudio==2.3.1
/opt/e2e-a090-venv/bin/pip install -r requirements/torch_cpu.txt --index-url https://download.pytorch.org/whl/cpu
/opt/e2e-a090-venv/bin/pip install -r requirements/a090.txt
```

---

## 5. 下载上游仓库、权重与数据集

> 国内服务器建议全程设置 `export HF_ENDPOINT=https://hf-mirror.com`（实测 8–11 MB/s，支持断点续传）。

### 5.1 拉取三个官方上游仓库（锁定 commit）+ IMS-Toucan

```bash
export E2E_PYTHON=/opt/e2e-venv/bin/python   # GPU 机可改为 /opt/e2e-gpu-venv/bin/python

# 1) 自动克隆并锁定 3 个官方仓库到 third_party/：
#    - E2E-VGuard            @ f303c1d7
#    - Enkidu                @ 93c388e4
#    - speaker-anonymization @ 0e688e40 (codeswitching 分支)
python3 tasks.py upstream

# 2) 在 third_party/E2E-VGuard/ 下建立相对软链 -> ../../checkpoints
python3 tasks.py link

# 3) 拉取 a090 依赖的 IMS-Toucan 模块
$E2E_PYTHON tools/fetch_toucan.py
```

### 5.2 下载并校验三篇论文模型权重

#### 方式 A（推荐，助教与队友一键离线复现）：百度网盘分包下载

已将三篇论文全部预训练权重与自训 `Enkidu-Plus` 补丁按论文分目录去重归档（共 **12.33 GB，70 个文件**，附带 `RESTORE_GUIDE.txt` 路径对照表与 `SHA256SUMS.txt` 完整性校验清单）：

- **百度网盘链接**：https://pan.baidu.com/s/1l4YpAV_wWt9jYa3A6X6WFQ?pwd=xsnq
- **提取码**：`xsnq`

| 网盘分包目录 | 大小 | 包含权重 | 下载后还原目标路径 |
| :--- | :---: | :--- | :--- |
| **`00_shared_common/`** *(必下)* | 4.52 GB | `ecapa`、`whisper`（`base / medium / large-v3`）、`dnsmos/sig_bak_ovr.onnx` | `checkpoints/` 合并至 `<repo>/checkpoints/`；`sig_bak_ovr.onnx` 放至运行脚本指定的 DNSMOS 路径 |
| **`01_a001_E2E_VGuard/`** | 3.53 GB | `VITS`、`GSV`、`StyleTTS2`、`CosyVoice`、`wav2vec2-base-960h`、`wavlm` + GSV 预训练编码器（`chinese-hubert-base` / `chinese-roberta-wwm-ext-large`）+ StyleTTS2 `Utils/{ASR,JDC,PLBERT}` | `checkpoints/` → `<repo>/checkpoints/`；`gsv_pretrained/` → `third_party/E2E-VGuard/tts_models/gsv/GPT_SoVITS/pretrained_models/`；`styletts2_utils/` → `third_party/E2E-VGuard/tts_models/styletts2/Utils/` |
| **`02_a009_Enkidu/`** | 3.75 GB | `a009/`（含自训 `Enkidu-Plus` 4 组消融与中文 `.npz`）、`asv/`（CAM++ / ERes2Net / ResNet / X-Vector）、`xtts/`、`coqui_models/coqui_models.tar`（6-TTS + 2-Vocoder） | `checkpoints/` → `<repo>/checkpoints/`；`coqui_models.tar` 解压至 `<repo>/coqui_models/` |
| **`03_a090_CS_Voice_Anon/`** | 0.53 GB | `a090/`（`Aligner.pt` / `ToucanTTS.pt` / `Vocoder.pt` / `embedding_gan.pt`）、`a090_extras/`（`asv_orig.zip` + `IMS-Toucan.zip`） | `checkpoints/a090/` → `<repo>/checkpoints/a090/`；`asv_orig.zip` 解压至 `third_party/speaker-anonymization/models/` |

#### 方式 B：通过脚本从 HuggingFace 镜像在线拉取

```bash
# ---- a001 权重（VITS / GPT-SoVITS / StyleTTS2 / CosyVoice CAM++ / WavLM / wav2vec2 / ECAPA / Whisper / DNSMOS）----
HF_ENDPOINT=https://hf-mirror.com python3 tasks.py pull-weights
HF_ENDPOINT=https://hf-mirror.com $E2E_PYTHON tools/download_data.py --group weights
# 校验全部权重 sha256 与存在性
$E2E_PYTHON tools/check_weights.py

# ---- a009 权重（Coqui 6 TTS：Speedy-Speech / FastPitch / Glow-TTS / Tacotron2-DDC / Tacotron2-DCA / YourTTS）----
HF_ENDPOINT=https://hf-mirror.com /opt/e2e-tts-venv/bin/python tools/fetch_coqui_models.py
/opt/e2e-tts-venv/bin/python tools/fix_yourtts_config.py
# 注：a009 的 5 个 VoxCeleb ASV（ECAPA/X-Vector/ResNet/Cam++/ERes2Net）在首次标定时自动经 ModelScope/HF 缓存

# ---- a090 权重（ToucanTTS_Meta / Vocoder / embedding_gan / VPC asv_orig / spkrec-ecapa / LID，复用本地 whisper/large-v3.pt）----
HF_ENDPOINT=https://hf-mirror.com /opt/e2e-a090-venv/bin/python tools/fetch_a090_models.py
```

### 5.3 下载与整理数据集

#### ① 公开可直连语料（一键脚本）
```bash
# 查看全部内置下载项、体积与直链
$E2E_PYTHON tools/download_data.py --list

# 下载基础数据集（LibriTTS / LibriSpeech test & dev / THCHS-30 等；加 --all 含 train-clean-100 大件）
HF_ENDPOINT=https://hf-mirror.com $E2E_PYTHON tools/download_data.py --group data --all

# 下载 CMU ARCTIC（a001 跨数据集）、AISHELL-1（a009 中文）、VCTK（a090 VPC，走 hf-mirror）
HF_ENDPOINT=https://hf-mirror.com $E2E_PYTHON tools/fetch_arctic.py
HF_ENDPOINT=https://hf-mirror.com $E2E_PYTHON tools/fetch_aishell.py
HF_ENDPOINT=https://hf-mirror.com $E2E_PYTHON tools/fetch_vctk.py

# 构建 a090 VPC Kaldi（全量 vpc_data + 快速 5F+5M vpc_data_fast）并校验
/opt/e2e-a090-venv/bin/python tools/build_a090_vpc_kaldi.py --out third_party/data/vpc_data --full --validate
/opt/e2e-a090-venv/bin/python tools/build_a090_vpc_kaldi.py --out third_party/data/vpc_data_fast --validate

# 构建 a090 中英混说 BAAI/CS-Dialogue（SEAME 的开源替代，CC-BY-NC-SA-4.0，60人/12,443条）
# 先从 hf-mirror 拉取 BAAI/CS-Dialogue 到 third_party/data/cs_dialogue_raw，再建 Kaldi：
/opt/e2e-a090-venv/bin/python tools/build_a090_csdialogue_kaldi.py \
  --raw-dir third_party/data/cs_dialogue_raw --out third_party/data/csdialogue/kaldi --full --validate
/opt/e2e-a090-venv/bin/python tools/build_a090_csdialogue_kaldi.py \
  --raw-dir third_party/data/cs_dialogue_raw --out third_party/data/csdialogue_fast/kaldi --validate
```

#### ② 需免费学术注册 / 授权语料
| 语料 | 用途 | 获取方式与本地整理脚本 |
| :--- | :--- | :--- |
| **CommonVoice 26.0 fr-FR** | a009 Table 7 法语 | Mozilla Data Collective 免费下载（CC0）→ `$E2E_PYTHON tools/build_commonvoice_manifest.py` |
| **Bangor MIAMI**（西英混说） | a090 Table 3A | TalkBank 免费学术账号下载 41 组双声道音频 → 上游 `third_party/speaker-anonymization/data_preparation/prepare_miami.py` |
| **SEAME**（LDC2015S04 付费） | a090 Table 3B（原论文） | 因属付费商业授权，本仓库采用开源 **`BAAI/CS-Dialogue`** 等口径替代（详见上节） |

---

## 6. 环境体检与 CPU 冒烟验证

在正式跑大实验前，建议按顺序跑完以下自检（不依赖 GPU，几分钟即可确认全链路正常）：

```bash
# 1) 单元测试（34 项快测，~30 秒）
/opt/e2e-venv/bin/python -m pytest -q tests

# 2) 全量环境/权重/数据/依赖体检（预期: 26 PASS / 0 FAIL）
HF_HUB_OFFLINE=1 /opt/e2e-venv/bin/python tools/check_env.py

# 3) a001 最小冒烟（2 条保护 + 指标落盘）
HF_HUB_OFFLINE=1 /opt/e2e-venv/bin/python tools/evaluate.py \
  --exp paper_table --manifest libritts_train100_80_20_test --limit 2 --epochs 50 --device cpu --tag smoke_a001

# 4) a001 GSV 克隆三段式自检（加 --dry-run 仅检路径；去掉后 --limit 1 实跑 1 条约 47s）
HF_HUB_OFFLINE=1 /opt/e2e-venv/bin/python tools/clone_tts.py \
  --tts gsv --run results/runs/<上面生成的目录> --manifest libritts_train100_80_20_test --dry-run

# 5) a090 B2 基线 + 官方 ASV EER 冒烟（预期 0 NaN）
/opt/e2e-a090-venv/bin/python tools/a090_b2_baseline.py \
  --vpc-data third_party/data/vpc_data_fast --out-formatted third_party/results/vpc_fast/formatted_data/b2
/opt/e2e-a090-venv/bin/python tools/run_a090_eval.py \
  --config deploy/a090_eval_vpc_test.yaml --step asv \
  --eval-data-dir third_party/results/vpc_fast/formatted_data/b2 --exp-dir third_party/exp/smoke_b2
```

---

## 7. 三篇论文使用方式与完整复现命令

> **通用规范**：所有评测命令均自动在 `results/runs/<timestamp>_<gitsha>_<slug>_<exp>_<tag>/` 下保存 `metrics.json`、`config.json`、`env.json`、`cmd.txt`、`stdout.log` 与音频文件，支持断点续跑与结果追溯。

### 7.1 a001 · E2E-VGuard（推荐 GPU：`--device cuda`）

```bash
PY=/opt/e2e-gpu-venv/bin/python   # 无 GPU 时改为 /opt/e2e-venv/bin/python 并设 --device cpu
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

# 1) LibriTTS 主表评测（推荐使用 243 说话人轮询交错清单；支持 --skip/--limit 多进程并发分片）
#    V100 16GB 推荐单卡开 3 个并发进程（每进程 ~3.5 GB 显存，GPU 利用率 98%，合计 ~50-57 条/h）
$PY -u tools/evaluate.py --exp paper_table --manifest libritts_train100_80_20_full_interleaved \
  --skip 0 --limit 350 --epochs 500 --device cuda --tag libri_s0

# 2) 多分片去重合并并重算全局均值
$PY tools/merge_a001_shards.py \
  --runs "results/runs/*_a001_paper_table_libri_s*" \
  --out results/runs/a001_libri_merged/metrics.json

# 3) Table 4 四项损失消融（full / no_fea / no_asr / no_psy_l2，支持 --variants 拆成两路并行）
$PY -u tools/evaluate.py --exp ablation --manifest libritts_train100_80_20_full_interleaved \
  --limit 50 --variants full,no_fea --epochs 500 --device cuda --tag ablation_p1
$PY -u tools/evaluate.py --exp ablation --manifest libritts_train100_80_20_full_interleaved \
  --limit 50 --variants no_asr,no_psy_l2 --epochs 500 --device cuda --tag ablation_p2

# 4) 跨数据集 / 跨语种全量评测（CMU ARCTIC 60条 / THCHS-30 中文 100条）
$PY -u tools/evaluate.py --exp paper_table --manifest arctic_6spk_n60 --epochs 500 --device cuda --tag arctic_n60
$PY -u tools/evaluate.py --exp paper_table --manifest thchs30_n100 --epochs 500 --device cuda --tag thchs30_n100

# 5) 11 信道鲁棒性矩阵（MP3/AAC/Opus/降采样/加噪/低通/变速/裁剪，每 5 条自动落盘）
$PY -u tools/evaluate.py --exp matrix --manifest libritts_train100_80_20_full_interleaved \
  --limit 100 --epochs 500 --device cuda --tag matrix_n100

# 6) Targeted 音色模式对照
$PY -u tools/evaluate.py --exp paper_table --manifest libritts_train100_80_20_full_interleaved \
  --limit 30 --timbre-mode targeted --epochs 500 --device cuda --tag targeted_n30

# 7) Table 2 GSV v2 真实零样本克隆攻击（自动识别 CUDA FP16；CPU 机自动走三段式防 OOM）
$PY -u tools/clone_tts.py --tts gsv --run results/runs/<主表run目录> \
  --manifest libritts_train100_80_20_full_interleaved --limit 200 --whisper-model medium

# 8) DNSMOS P.835 语音质量打分
$PY tools/mos_proxy.py --dir results/runs/<主表run目录>/audio
```

### 7.2 a009 · Enkidu（纯 CPU 即可全量完成）

```bash
PY=/opt/e2e-venv/bin/python
TTS_PY=/opt/e2e-tts-venv/bin/python
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

# 1) 标定 5 个 VoxCeleb ASV 的 EER 阈值（ECAPA / X-Vector / ResNet / Cam++ / ERes2Net）
$PY tools/calibrate_asv_thresholds.py \
  --asv ecapa,xvector,resnet,campplus,eres2net \
  --out results/asv_thresholds_calibrated.json

# 2) 一键运行英文真实 UFP 端到端评测（70训/30测 + 5 ASV + 6 TTS + DNSMOS + 分进程 Whisper）
bash deploy/run_a009_real_ufp.sh paper 40

# 3) 跨语种复现（Table 7：法语 CommonVoice / 中文 AISHELL-1）
$PY tools/evaluate_a009.py --manifest commonvoice_fr_n100 --train 70 --test 30 --steps 40 --mode paper --tag table7_fr
$PY tools/evaluate_a009.py --manifest aishell_n100 --train 70 --test 30 --steps 40 --mode paper --tag table7_zh

# 4) 6 TTS 克隆与双口径 SPR/DPR 计算
$TTS_PY tools/tts_clone.py --batch --run results/runs/<a009_run目录>
$PY tools/spr_dpr.py --run results/runs/<a009_run目录> --thresholds results/asv_thresholds_calibrated.json
```

### 7.3 a090 · Code-Switching Voice Anonymization（CPU 平衡集 / GPU 全量）

```bash
A090_PY=/opt/e2e-a090-venv/bin/python
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 A090_NUM_THREADS=8

# 1) B2（McAdams）纯信号处理基线（零权重，秒级）
$A090_PY tools/a090_b2_baseline.py \
  --vpc-data third_party/data/vpc_data_fast \
  --out-formatted third_party/results/vpc_fast/formatted_data/b2

# 2) GANmulti 两段式匿名化（先预计算 Whisper 文本，再跳过 ASR 跑 Toucan+GAN+HiFi-GAN；GPU 机自动 CUDA+FP16）
#    - 快速 5F+5M 版：deploy/a090_anon_{vpc_fast_test,miami_fast_*,csdialogue_fast_*}.yaml
#    - 全量 29,735 条版：deploy/a090_full_anon_{libri_test,vctk_test,miami_*,csdialogue_*}.yaml
$A090_PY tools/a090_precompute_asr.py --config deploy/a090_full_anon_libri_test.yaml
A090_SKIP_ASR=1 $A090_PY tools/run_a090_anon.py --config deploy/a090_full_anon_libri_test.yaml --gpu_ids 0

# 3) 官方评测（GPU 大内存机可用 --step all；15 GB CPU 机务必分两次跑 --step asv 和 --step asr）
$A090_PY tools/run_a090_eval.py --config deploy/a090_full_eval_libri_test.yaml --step all --gpu-ids 0 \
  --eval-data-dir third_party/results/vpc_full_libri/formatted_data/ims_sttts \
  --exp-dir third_party/exp/vpc_full_libri_ganmulti
```

### 7.4 Web 交互演示与单条体验

统一 FastAPI 后端与单页前端支持上传任意音频、实时切换 `a001 / a009 / a090` 对比保护前后波形、频谱、ASR 转写与声纹相似度：

```bash
# 命令行单条保护冒烟
python3 tasks.py demo

# 启动 Web 服务（默认监听 127.0.0.1:8000）
python3 tasks.py serve
```

若服务跑在远端 Linux 服务器上，**无需开放 8000 公网端口**，在本地电脑执行 SSH 隧道即可访问 `http://127.0.0.1:8000`：
```bash
ssh -L 8000:127.0.0.1:8000 <user>@<SERVER_IP>
```

---

## 8. 多人协作与共享服务器规范

如果多人共同接入一台测试服务器联调，请严格遵守：
1. **独立账号 + 公钥登录**：每人使用独立非 root 账号与 `ed25519` 公钥登录；**严禁将任何服务器 IP、密码、HuggingFace / GitHub Token 写入 Git 仓库或文档**。
2. **只读共享大资产，各自维护代码副本**：全局共享 `/opt/e2e/checkpoints`、`/opt/e2e/third_party` 与 3 套 venv；每位成员在自己目录下 `git clone` 并用软链指向共享权重/语料，避免相互覆盖 `results/runs/`。
3. **15 GB 内存互斥**：开跑前先执行 `free -h && ps aux | grep python`，严禁在 15 GB 机器上并行启动两个大模型任务，或在同一进程同时常驻 Whisper-large-v3 与 Toucan / GSV / 多 ASV。
4. **按需 GPU 定时备份**：使用按需/定时释放 GPU 服务器时，务必通过 `nohup` 挂后台运行，并在持久主机配置 `rsync` 定时拉取 `results/runs/` 与 `exp/`。

---

## 9. 常见问题排坑与实验边界

### 9.1 实测踩坑速查（FAQ）

| 报错 / 现象 | 原因 | 一键解决方案 |
| :--- | :--- | :--- |
| `pip install openai-whisper` 报 `No module named pkg_resources` | 新版 `setuptools>=81` 在 PEP-517 隔离构建中移除 `pkg_resources` | 先装 `setuptools==75.6.0 wheel cython`，再用 `pip install --no-build-isolation pesq openai-whisper` |
| `LocalEntryNotFoundError: microsoft/wavlm-base-plus`（离线模式） | `src/core/config.py` 默认将 `HF_HOME` 设为 `<repo>/.cache/hf` 而非 `~/.cache/huggingface` | 同步或软链 `ln -sfn ~/.cache/huggingface <repo>/.cache/hf` |
| a001 在 V100 上单进程 GPU 利用率仅 25% | `campplus.onnx` 经 `onnx2torch` 转出 3,206 个节点，默认在 CUDA 上做 shape 运算导致频繁同步 | 本仓库 [`compat.py`](src/plugins/a001/compat.py) 已内置无损 `CPU-SHAPE` 补丁，并推荐单张 16 GB V100 开 **3 进程并发** |
| a090 在 8 核 CPU 上极慢（只吃 1 核） | 上游 `ims_asr.py` 在 import 时硬调用 `torch.set_num_threads(1)` | 统一走 [`tools/run_a090_anon.py`](tools/run_a090_anon.py) 并设 `A090_NUM_THREADS=8` |
| 15 GB 服务器跑 a090 / a001 GSV 触发 OOM Kill | Whisper-large-v3 与 Toucan / GSV 同时常驻内存 | 严格使用两段式（`a090_precompute_asr.py` → `A090_SKIP_ASR=1`）与三段式（`clone_tts.py --tts gsv`） |

### 9.2 已知复现边界（答辩透明声明）
1. **客观质量代理**：无人工主观 MOS 被试，统一采用 **DNSMOS P.835 + PESQ + STOI + SNR** 作为客观自然度与不可感知性代理。
2. **受限商业数据替代**：a090 Table 3 原论文 **SEAME（LDC2015S04）** 为付费商业授权语料，已使用开源中英混说语料 **`BAAI/CS-Dialogue`（CC-BY-NC-SA-4.0）** 按相同 `en/zh/cs` + 男女独立 trials 口径替代。
3. **非训练基线范围**：a001 完整复现以原论文主方法 + Table 4 消融 + GSV v2 真实克隆 + 跨数据集（ARCTIC/THCHS-30）+ 11 信道矩阵 + Targeted 模式为主（未额外从零训练外部 6 套 TTS 攻击模型）；a090 完整覆盖 **Original / B2 / GANmulti** 对比。

---

## 10. 参考文献

- **a001**：Zhang et al., *E2E-VGuard: Adversarial Prevention for Production LLM-based End-to-End Speech Synthesis*, NeurIPS 2025.
- **a009**：*Enkidu: Universal Frequential Perturbation for Real-Time Voice Privacy Protection*, ACM MM 2025.
- **a090**：Meyer, Kolos, Vu, *First Steps Towards Voice Anonymization for Code-Switching Speech*, Interspeech 2025.
