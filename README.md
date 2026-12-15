# 三篇语音隐私保护 / 反克隆论文复现（a001 · a009 · a090）

> 课程：语音识别与合成 · 大作业（开源三篇：**a001 / a009 / a090**）
> 仓库：`https://github.com/nothing-4413/e2e`
> **最新复现进度与 GPU 排期**：[`PROGRESS.md`](PROGRESS.md) ｜ 队友快速验证指南：[`docs/TEAMMATE_VERIFY.md`](docs/TEAMMATE_VERIFY.md) ｜ 服务器交接文档：[`docs/HANDOFF.md`](docs/HANDOFF.md)

三篇论文均为**主动语音隐私保护**，但保护机制与评测口径完全不同：

| 项 | a001 E2E-VGuard | a009 Enkidu | a090 CS Voice Anonymization |
| --- | --- | --- | --- |
| 论文 | NeurIPS 2025，[arXiv:2511.07099](https://arxiv.org/abs/2511.07099) | ACM MM 2025，[arXiv:2507.12932](https://arxiv.org/abs/2507.12932) | Interspeech 2025（`meyer25_interspeech`） |
| 机制 | 免训练，逐条音频 500 步波形域对抗扰动 | 单说话人 70 条训通用频域扰动 UFP + 30 条实时叠加 | ASR → GAN 伪声纹 → 多语种 TTS 重合成（GANmulti）+ B2 基线 |
| 实时性 | 慢（逐条反传，不可实时） | **实时（RTC < 0.001）** | 级联重合成（两段式防 OOM） |
| 复现进度 | 🔄 **2×V100 6 进程并发运行中**（主表 243 说话人轮询交错 `n=1000+` + 消融/ARCTIC/THCHS30/11 信道/Targeted 全套，详见 [`PROGRESS.md`](PROGRESS.md)） | ✅ **100% 全量完成**（英/法/中三语 + 6×5 SPR/DPR + Table 4 + 响度消融） | ✅ 5F+5M 三大基准完成；⏳ **全量 29,735 条已预装排入 GPU1 自动接棒** |

---

## 0. 三篇复现前提总览（Ubuntu 22.04 服务器已校验：`26 PASS / 1 WARN / 0 FAIL`）

| 论文 | 环境与权重 | 数据集（均已完成划分/校验） | 核心代码与评测链 |
| --- | --- | --- | --- |
| **a001** | `/opt/e2e-venv`（CPU）与 `/opt/e2e-gpu-venv`（CUDA 12.1 + torch 2.3.1 + Linux **PESQ** + Whisper + 全部编码器/ECAPA/DNSMOS） | LibriTTS `train-clean-100` 全量 80/20（**6,647** 条）+ **243 说话人轮询交错版**（`libritts_train100_80_20_full_interleaved.jsonl`）、CMU ARCTIC（60 条 / 6 人）、THCHS30（100 条） | `src/plugins/a001/compat.py`（`onnx2torch` CPU-Shape 无损提速，`diff=0`）、`tools/evaluate.py`（断点续跑/消融 ECAPA+落盘/信道矩阵增量落盘）、`tools/clone_tts.py`、`tools/merge_a001_shards.py` |
| **a009** | `/opt/e2e-venv` + `/opt/e2e-tts-venv`（Coqui **TTS 0.22.0**）；6 TTS（5 个 LJSpeech 微调 + YourTTS 零样本，含 Glow-TTS/神经声码器挂载修复）+ 5 VoxCeleb ASV（ECAPA/X-Vector/ResNet/Cam++/ERes2Net）+ DNSMOS | **英文**：LibriSpeech spk4446（70/30，`librispeech_spk4446_aligned100.jsonl`）+ `train-clean-100` 池；**中文**：AISHELL-1 S0002（`aishell_n100.jsonl`）；**法语**：CommonVoice 26.0 fr-FR（`commonvoice_fr_n100.jsonl`） | `src/plugins/a009/paper_align.py`（论文 Alg.1/2 对齐模式）、`tools/evaluate_a009.py`（落盘受保护音 + PESQ/CER/STOI/WER/SECS/RTC）、`tools/tts_clone.py`、`tools/spr_dpr.py`（双口径）、`tools/calibrate_asv_thresholds.py`、`deploy/run_a009_real_ufp.sh` |
| **a090** | `/opt/e2e-a090-venv`（torch 2.3 + `speechbrain==1.0.0` + `espnet` + `pyloudnorm` + `espeak-ng 1.50` + `dragonmapper` + `codeswitch-spaeng-lid-lince`）；ToucanTTS v3 + Vocoder + GAN + VPC `asv_orig` + 本地 Whisper-large-v3 shim | **Table 2（VPC）**：VCTK 44,455 条 + LibriSpeech（全量 `vpc_data` 与快速 `vpc_data_fast`）；**Table 3（双语码转换全覆盖）**：**Bangor MIAMI 西英混说**（41 组双声道 / 34 人 / 9 Kaldi 目录）+ **`BAAI/CS-Dialogue` 中英混说**（SEAME 开源替代，60 人 / 12,443 条 `dev+test` / 18 Kaldi 目录，全量与快速版均已校验） | `tools/a090_asr_shim.py`、`tools/a090_precompute_asr.py` + `tools/run_a090_anon.py`（两段式防 OOM）、`tools/run_a090_eval.py` + `deploy/a090_eval_{vpc,csdialogue}.yaml`、`tools/build_a090_{vpc,csdialogue}_kaldi.py`、`tools/a090_b2_baseline.py`、`tools/a090_eval_eer.py` |

> **关键原则**：三个上游官方仓库（`third_party/{E2E-VGuard, Enkidu, speaker-anonymization}`）**零修改**，所有兼容垫片、论文对齐模式与 OOM 防护全部放在 `src/` 与 `tools/` 外层。

---

## 1. 快速开始

### 1.1 队友 Linux 服务器 / 多人协作验证（推荐）

完整 5 步指南见 **[`docs/TEAMMATE_VERIFY.md`](docs/TEAMMATE_VERIFY.md)**，核心流程如下：

```bash
git clone https://github.com/nothing-4413/e2e.git e2e-vguard
cd e2e-vguard

# 1) 拉取锁定 commit 的上游仓库与 IMS-Toucan
python tasks.py upstream
python tools/fetch_toucan.py

# 2) 按 3 个独立 venv 安装依赖（避免 Coqui TTS 0.22 与 SpeechBrain/torch 冲突）
#    - 主环境：requirements/torch_cpu.txt（或 torch_cu121.txt）+ requirements/core.txt + pesq + modelscope
#    - a009 TTS：requirements/torch_cpu.txt + requirements/a009_tts.txt
#    - a090：requirements/torch_cpu.txt + requirements/a090.txt

# 3) 运行单元测试与全量环境体检（秒级，不加载大模型）
/opt/e2e-venv/bin/python -m pytest -q tests
HF_HUB_OFFLINE=1 /opt/e2e-venv/bin/python tools/check_env.py
```

### 1.2 共享测试服务器接入规范（多人协作）

若队友直接接入同一台 Linux 测试机联合验证，请遵守以下安全与防冲突约定（**切勿把服务器 IP / 密码写入 Git**）：

1. **独立账号 + 公钥登录**：管理员为每位队友创建非 root 账号（`adduser <name>`），通过 `ssh-keygen -t ed25519` 交换公钥（`~/.ssh/authorized_keys`）登录，而非共享 `root` 密码。
2. **复用共享只读资产，各跑各的克隆目录**：权重（`/opt/e2e/checkpoints`）、语料与上游库（`/opt/e2e/third_party`）以及 3 个 venv（`/opt/e2e-venv`、`/opt/e2e-tts-venv`、`/opt/e2e-a090-venv`）全局只读复用；队友在自己的 `~/e2e-vguard` 目录用软链指向共享权重/数据，避免相互覆盖输出。
3. **15 GB 内存互斥约束**：开跑前先看 `free -h` 与 `ps aux | grep python`，**严禁**在同一 15 GB 机器上并行启动两个大模型任务，或在同一进程内同时加载 Whisper-large-v3 与 Toucan / GSV / 5 ASV（统一走两段式脚本 + `OMP_NUM_THREADS=4`）。
4. **本地演示端口转发**（无需开放公网端口）：`ssh -L 8000:127.0.0.1:8000 <user>@<SERVER_IP>`，然后在自己电脑浏览器打开 `http://127.0.0.1:8000`。

### 1.3 本地演示服务（FastAPI + 单页前端）

三篇均按 `src/plugins/<slug>/adapter.py` 接入统一后端 `/api/*`，前端下拉框可切换 `a001 / a009 / a090`：

```bash
python tasks.py setup   # Windows / 本地快速初始化
python tasks.py demo    # 单条保护冒烟
python tasks.py serve   # 浏览器打开 http://127.0.0.1:8000
```

---

## 2. CPU 冒烟验证清单（复现前必检）

以下为无 GPU 环境下的最小端到端链路自检（仅确认代码、权重、数据与评测口径跑通，不含正式复现指标）：

| 论文 | 冒烟检查项 | 验证命令（Linux CPU） | 状态 |
| --- | --- | --- | --- |
| **公共** | 全量环境体检 + 单元测试 | `HF_HUB_OFFLINE=1 /opt/e2e-venv/bin/python tools/check_env.py` & `pytest -q tests` | ✅ 已通过（`26 PASS / 0 FAIL`） |
| **a001** | 单条/小批保护 + 指标 + 断点续跑 | `/opt/e2e-venv/bin/python tools/evaluate.py --exp paper_table --manifest libritts_train100_80_20_test --limit 2` | ✅ 已通过 |
| **a001** | GSV 克隆权重/路径三段式 `--dry-run` | `HF_HUB_OFFLINE=1 /opt/e2e-venv/bin/python tools/clone_tts.py --tts gsv --run <run_dir> --manifest libritts_train100_80_20_test --dry-run` | ✅ 已通过 |
| **a001** | GSV 1 条真实 CPU 推理 + Whisper/ECAPA | `HF_HUB_OFFLINE=1 /opt/e2e-venv/bin/python tools/clone_tts.py --tts gsv --run <run_dir> --manifest libritts_train100_80_20_test --limit 1 --whisper-model medium` | ✅ 已通过（三段式防 OOM，47s） |
| **a009** | 5 ASV EER 阈值标定（短句池） | `HF_HUB_OFFLINE=1 /opt/e2e-venv/bin/python tools/calibrate_asv_thresholds.py --asv ecapa,xvector,resnet,campplus,eres2net --out results/asv_thresholds_calibrated.json` | ✅ 已通过 |
| **a009** | 三语数据校验 + 6 TTS 推理 + 5 ASV SPR/DPR + DNSMOS + Whisper | `bash deploy/run_a009_real_ufp.sh paper 40`（分进程跑 Whisper 防 OOM） | ✅ 已通过 |
| **a090** | VPC Kaldi（全量/快速）+ MIAMI 西英混说结构校验 | `/opt/e2e-a090-venv/bin/python tools/build_a090_vpc_kaldi.py --out /opt/e2e/third_party/data/vpc_data --validate` | ✅ 已通过 |
| **a090** | GANmulti 两段式匿名化（ASR 预计算 + 合成） | `a090_precompute_asr.py` → `A090_SKIP_ASR=1 run_a090_anon.py` | ✅ 已通过 |
| **a090** | `vpc_data_fast` / `csdialogue_fast` B2 基线 + 官方 `run_a090_eval.py --step asv` 真实非 NaN EER | `tools/a090_b2_baseline.py` → `tools/run_a090_eval.py --config deploy/a090_eval_{vpc,csdialogue}.yaml --step asv` | ✅ 已通过（VPC 36 行 + CS-Dialogue 18 行全有限 EER，0 NaN） |

---

## 3. 权重与数据（不进 Git）

大体积权重（~8 GB）与原始语料（~40 GB）通过 `.gitignore` 排除，只保留锁定清单（`weights/manifest.json`、`data/manifests/*.jsonl`）：

| 类别 | 组件 / 数据集 | 获取方式 / 说明 |
| --- | --- | --- |
| **a001 权重** | VITS / GPT-SoVITS（+ cnhubert + RoBERTa）/ StyleTTS2 / CosyVoice / WavLM / wav2vec2 / ECAPA / Whisper / DNSMOS | `python tasks.py pull-weights` + `tools/download_data.py`；国内建议 `HF_ENDPOINT=https://hf-mirror.com`；VITS 走 Google Drive |
| **a009 权重** | Coqui 6 TTS（Speedy-Speech / FastPitch / Glow-TTS / Tacotron2-DDC / Tacotron2-DCA / YourTTS）+ 5 VoxCeleb ASV（SpeechBrain + ModelScope `damo/speech_*_sv_en_voxceleb_16k`） | `tools/fetch_coqui_models.py` + `tools/fix_yourtts_config.py`；`tools/tts_finetune.py` 在受害者 70 条上微调 5 个单说话人模型 |
| **a090 权重** | `ToucanTTS_Meta.pt` / `Vocoder.pt` / `embedding_gan.pt` / VPC `asv_orig` / `spkrec-ecapa-voxceleb` / `codeswitch-spaeng-lid-lince` / 复用本地 `whisper/large-v3.pt` | `tools/fetch_a090_models.py` + `tools/fetch_toucan.py` |
| **公开语料** | LibriTTS、LibriSpeech、VCTK（hf-mirror `arampacha/vctk_22kHz`）、CMU ARCTIC、THCHS30、AISHELL-1、**`BAAI/CS-Dialogue`**（hf-mirror，中英混说开源替代 SEAME，CC-BY-NC-SA-4.0） | `tools/download_data.py`、`tools/fetch_{arctic,aishell,vctk}.py`、`tools/build_a090_csdialogue_kaldi.py` |
| **需免费注册/授权语料** | CommonVoice 26.0 法语（Mozilla Data Collective CC0）、Bangor MIAMI（TalkBank 免费学术账号）；原论文 SEAME（LDC2015S04 付费）已由开源 `BAAI/CS-Dialogue` 替代 | 分别由 `tools/build_commonvoice_manifest.py`、上游 `prepare_miami.py` 与 `tools/build_a090_csdialogue_kaldi.py` 整理 |

权重完整性校验：`python tools/check_weights.py`。

---

## 4. 常用命令速查

| 任务 | 命令 |
| --- | --- |
| 环境体检 & 单测 | `HF_HUB_OFFLINE=1 python tools/check_env.py` / `python -m pytest -q tests` |
| **a001** 主评测 / 消融 / 信道矩阵 | `python tools/evaluate.py --exp paper_table\|ablation\|matrix --manifest libritts_train100_80_20_full_interleaved --skip 0 --limit N --device cuda` |
| **a001** Table 2 GSV 克隆（三段式防 OOM） | `python tools/clone_tts.py --tts gsv --run results/runs/<dir> --manifest <name>`（加 `--dry-run` 仅自检） |
| **a001** GPU 分片结果合并 | `python tools/merge_a001_shards.py --runs results/runs/*shard* --out results/merged/metrics.json` |
| **a009** 5 ASV EER 阈值标定 | `HF_HUB_OFFLINE=1 python tools/calibrate_asv_thresholds.py --asv ecapa,xvector,resnet,campplus,eres2net --out results/asv_thresholds_calibrated.json` |
| **a009** 真实 UFP 端到端一键流水线 | `bash deploy/run_a009_real_ufp.sh paper 40` |
| **a009** 单步 UFP / 克隆 / SPR-DPR / DNSMOS | `tools/evaluate_a009.py`、`tools/tts_clone.py --batch`、`tools/spr_dpr.py --thresholds ...`、`tools/mos_proxy.py --dir ...` |
| **a090** 组织并校验 VPC Kaldi（VCTK + Libri） | `python tools/build_a090_vpc_kaldi.py --out third_party/data/vpc_data --full`（快速版去掉 `--full`；`--validate` 仅校验） |
| **a090** 组织并校验 CS-Dialogue Kaldi（中英混说） | `python tools/build_a090_csdialogue_kaldi.py --raw-dir third_party/data/cs_dialogue_raw --out third_party/data/csdialogue/kaldi --full`（快速版去掉 `--full`） |
| **a090** B2（McAdams）基线 | `python tools/a090_b2_baseline.py --vpc-data third_party/data/vpc_data_fast --out-formatted third_party/results/vpc/formatted_data/b2` |
| **a090** GANmulti 两段式匿名化（自动 CUDA+FP16 / 防 CPU OOM） | `python tools/a090_precompute_asr.py --config deploy/a090_full_anon_libri_test.yaml` → `A090_SKIP_ASR=1 python tools/run_a090_anon.py --config deploy/a090_full_anon_libri_test.yaml --gpu_ids 0` |
| **a090** 官方评测（全量 `deploy/a090_full_eval_*.yaml`） | `python tools/run_a090_eval.py --config deploy/a090_full_eval_libri_test.yaml --step all --gpu-ids 0`（15 GB CPU 机分 `--step asv` / `--step asr`） |

---

## 5. 仓库目录结构

```text
├─ src/
│  ├─ core/               # config, io, seeds, metrics(SNR/PESQ/STOI/WER/CER), asv(5 后端), attacks, runner
│  └─ plugins/{a001,a009,a090}/   # 统一适配器、上游兼容垫片、a009 论文对齐模式、a090 引擎
├─ tools/                 # 数据下载/整理、VPC/CommonVoice 构建、ASV 标定、评测、克隆、B2 基线、分片合并
├─ deploy/                # Linux 建环/部署/评测 YAML 与一键流水线脚本
├─ data/manifests/        # 三篇论文的数据划分清单（.jsonl，含 sha256/dur/split）
├─ requirements/          # 主环境（core/gsv/torch_*）+ a009_tts.txt + a090.txt 精确版本锁
├─ tests/                 # 单元测试与回归测试（32+ 快测，默认跳过大模型 slow 用例）
├─ papers/{a001,a009,a090}/   # 论文卡片、精读笔记与复现对齐记录
├─ docs/                  # TEAMMATE_VERIFY.md, HANDOFF.md, deploy.md, linux_server.md 等
├─ app/{backend,frontend}/    # FastAPI 服务与可视化交互页面
└─ third_party/           # 上游官方仓库（gitignore，由 tasks.py upstream 拉取，零修改）
```

---

## 6. 已知约束与边界（复现报告声明项）

1. **硬件算力与 GPU 加速**：持久主机为 8 vCPU / 15 GB 无 GPU（适合 a009 全量与 a090 平衡集，严禁单进程同时常驻 Whisper-large-v3 与 Toucan/GSV）；a001 正式大规模评测与 a090 全量（29,735 条）采用 2× Tesla V100 16GB 按需节点，经 `compat.py` 无损 CPU-Shape 提速 + 单卡 3 进程并发，双卡合计速率 ~95–110 条/小时（详见 [`PROGRESS.md`](PROGRESS.md)）。
2. **受限数据替代**：a090 Table 3 原论文的 **SEAME（LDC2015S04）** 为付费商业授权语料，已采用 NeurIPS 2026 开源中英混说对话语料 **`BAAI/CS-Dialogue`（CC-BY-NC-SA-4.0）** 作为等口径替代（同样按 `en / zh / cs` + 男女独立 trials 组织），与已就绪的 **VPC（Table 2）** 及 **Bangor MIAMI（Table 3 西英混说）** 共同完整覆盖单语与双语码转换评测。
3. **非训练基线范围**：a001 Table 1 六列需微调 6 个外部 TTS、主观测评（人类 MOS）无被试，用 DNSMOS P.835 + PESQ + STOI 作为客观质量代理；a090 当前已内置 **B2** 与 **GANmulti**（SSL 基线待按需接入）。

---

## 7. 引用与声明

本仓库仅用于课程复现与学术研究，不对上游仓库源码做侵改。相关论文：
- **a001**：Zhang et al., *E2E-VGuard: Adversarial Prevention for Production LLM-based End-to-End Speech Synthesis*, NeurIPS 2025.
- **a009**：*Enkidu: Universal Frequential Perturbation for Real-Time Voice Privacy Protection*, ACM MM 2025.
- **a090**：Meyer, Kolos, Vu, *First Steps Towards Voice Anonymization for Code-Switching Speech*, Interspeech 2025.
