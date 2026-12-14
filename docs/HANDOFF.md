# 项目交接：三篇语音隐私论文复现（a001 / a009 / a090）

> 生成时间：2026-12-14 ｜ 服务器：华为云 ECS `124.70.77.58`（8 vCPU / 15 GB / 无 GPU / Ubuntu 22.04 / Python 3.10）
> 本地工作区：`D:\e2e\e2e-vguard`（git 仓库，最新提交见 `git log -1`）
> 服务器代码目录：`/opt/e2e-repro`（git clone，`third_party` 软链到 `/opt/e2e/third_party`）

---

## 0. 总体目标与约束

- 复现三篇开源语音保护论文，课程验收 **12/22**；
- 用户要求：**严格遵循论文**；数据全量、Linux 服务器实现；**当前阶段以“环境/代码/数据/评测”前提为主**，是否跑复现由用户逐次放行；
- a001 是**免训练**（逐条音频 500 步优化）；a009 有 UFP 训练（70/30）；a090 是匿名化 pipeline + 评测。
- 无 GPU：a001 全量测试集（6,647 条）在 CPU 上需约 1,528 小时，**不可能**；4090 约 181 小时。

---

## 1. 服务器环境

### 1.1 Python 环境（4 个 venv）

| venv | 用途 | 关键包 |
|---|---|---|
| `/opt/e2e-venv` | 主环境（a001/a009 评测） | torch 2.3.0+cpu、torchaudio 2.3.0、transformers 4.44.2、speechbrain 1.0.0、openai-whisper 20250625、numpy 1.23.5、PESQ 0.0.4（Linux 编译，可用） |
| `/opt/e2e-tts-venv` | a009 的 6 个 TTS | coqui-tts **0.22.0**、numpy 1.26.4 |
| `/opt/e2e-tts14-venv` | 备用（TTS 0.14.3，修 YourTTS 时建） | TTS 0.14.3 |
| `/opt/e2e-a090-venv` | a090 | torch 2.3.0+cpu、espnet、speechbrain **1.0.0**（新版不兼容 torch 2.3）、resampy、openai-whisper |

> 系统级：`espeak-ng 1.50`、`ffmpeg`、`nltk`（cmudict 123,455 词条）。

### 1.2 磁盘

- 云盘已扩容到 **200 G**（分区/文件系统已 growpart+resize2fs，在线）；
- 当前：197 G 总，**97 G 已用，93 G 可用**；
- 大件：`data/src`（LibriTTS 9.1 G、VCTK 13 G、THCHS30 7.6 G、LibriSpeech 6.3 G、ARCTIC 1.1 G、AISHELL 0.07 G）、`checkpoints` 8 G、`results` 6.5 G、venv 合计 11.7 G。

### 1.3 目录约定

```
/opt/e2e-repro/
├── src/                    # 我们的框架：core/{config,io,metrics,asv}, plugins/{a001,a009,a090}
├── tools/                  # 所有脚本（下载/划分/评测/微调/筛选…）
├── third_party/            # → /opt/e2e/third_party（E2E-VGuard / Enkidu / speaker-anonymization）
├── data/src/               # 数据集
├── data/manifests/         # 11 个 manifest（jsonl）
├── results/                # 运行产物（run 目录、日志、克隆、评测 JSON）
└── deploy/                 # 服务器脚本（setup/data/finetune/orchestrator）

/opt/e2e/checkpoints/       # 权重（VITS/GSV/StyleTTS2/CosyVoice/WavLM/wav2vec2/whisper/ecapa/asv/a090）
```

> a090 特殊：配置 `root_dir: ..`，因此 eval/anonymization 需要
> `/opt/e2e/third_party/{data,models,results}` 三个软链（已建）。

---

## 2. a001（E2E-VGuard，NeurIPS 2025）

### 2.1 数据（✅ 全量）

| 数据集 | 规模 |
|---|---|
| LibriTTS train-clean-100 | **33,236 条 wav（9.1 G）** |
| CMU ARCTIC（6 说话人） | **6,798 条（1.1 G）** |
| THCHS30 | **26,776 条（7.6 G）** |
| 全量 80/20 划分 | train 23,930 / val 2,659 / **test 6,647**，manifest `libritts_train100_80_20_full_test.jsonl`（sha `498ebea9`，10.7 h 音频） |

### 2.2 权重（✅ 全）

`checkpoints/{VITS,GSV,StyleTTS2,CosyVoice,wavlm,wav2vec2-base-960h,whisper,ecapa,asv}`
- GSV 依赖：chinese-hubert 361 M + chinese-roberta 1.3 G（config/vocab 已补齐）
- whisper：base / medium / **large-v3**（3,087,371,615 B）
- 5 个必需权重路径已逐一校验存在

### 2.3 代码/评测

- 上游 `third_party/E2E-VGuard` **零修改**；`src/plugins/a001/adapter.py` 负责 500 步 sign-PGD、UT/T、尾帧全覆盖、RTC 同步预热、whisper 优先从 `checkpoints/whisper` 加载；
- 评测：WER(Whisper-medium)、SIM(ECAPA)、PESQ、STOI、RTC；`tools/evaluate.py` 支持 `--skip` 断点续跑、每样本落盘（已修复 `exp_matrix` 中 `manifest_path` 未定义 bug）；
- 分片合并：`tools/merge_a001_shards.py` 支持 4090 多分片合并并校验 `manifest_sha256` 一致性；
- GSV Table 2 克隆链：`tools/clone_tts.py --tts gsv` 已改为三段式且不再加载 Toucan/A090Engine（防止 15 GB OOM），独立输出 `clones_gsv/` 与 `table2_gsv.json`，支持 `--dry-run` 自检；
- 环境自检：`tools/check_env.py` 已补齐 `ToucanTTS_Meta.pt`、VCTK、DNSMOS、`a090 asv_orig` 检查。

### 2.4 状态与缺口

- 已有数字（旧、n=20、4–8 s 子集）：SNR **16.47 dB**、PESQ 1.14（服务器实测样例）、STOI 0.8846、WER 99.7%、SIM 0.4145；
- **缺口：GPU**。全量 6,647 条 = CPU 1,528 h / 4090 181 h（约 550–720 元）；
- Table 2 GSV 克隆链代码与内存防护已就绪，待在服务器端到端试跑。

---

## 3. a009（Enkidu，MM 2025）

### 3.1 数据

| 项 | 状态 |
|---|---|
| LibriSpeech test-clean 单说话人 **4446：108 条候选**（含 100 条 70/30 + 补全的 8 条） | ✅ |
| 候选 manifest | `librispeech_spk4446_candidates108.jsonl`（108 行，sha256/dur） |
| AISHELL-1 单说话人 S0002：100 条 70/30 | ✅ `aishell_n100.jsonl` |
| LibriSpeech train-clean-100 全量 | ✅ 28,539 条 / 6.3 G |
| CommonVoice（法语，Table 7） | ✅ Common Voice 26.0 fr-FR（单说话人 `cvfr_d9c02385`，100 条 70/30，均长 4.57s）→ `commonvoice_fr_n100.jsonl` |

### 3.2 权重（✅ 6 TTS + 5 ASV）

**6 TTS**（`TTS_HOME=/opt/e2e-repro/.cache/tts_models`）：
- 5 个 LJSpeech 模型在受害者 70 条上 **30-epoch 微调**：fast_pitch / glow_tts / speedy_speech / tacotron2_ddc / tacotron2_dca → `results/tts_ft30/<tts>/run/*/best_model.pth`，映射 `results/ft_map30.json`；
- YourTTS：零样本（修好的关键：给缓存 config.json 写入 `language_ids_file`）。

**5 ASV**（`src/core/asv.py`）：
- `ecapa` / `xvector` / `resnet`：SpeechBrain，VoxCeleb；
- `campplus` / `eres2net`：**已换 VoxCeleb 版** `damo/speech_campplus_sv_en_voxceleb_16k`、`damo/speech_eres2net_sv_en_voxceleb_16k`（实测 same=0.78 / diff=0.08–0.12）；
- 论文同款（VoxCeleb 训练）的 3D-Speaker checkpoint 未公开，已用官方 VoxCeleb 版替代。

### 3.3 代码

| 文件 | 作用 |
|---|---|
| `src/core/asv.py` | 5 个 ASV 后端（speechbrain + modelscope） |
| `tools/tts_clone.py` | 6 TTS 克隆；`--batch` 批量（自动回退读 `*.trans.txt` 防索引错位）；`E2E_TTS_FINETUNED` 指向微调权重 |
| `tools/spr_dpr.py` | 论文 Eq.4/5 的 SPR/DPR（读克隆文件 + 5 ASV，支持 `--thresholds` 同时输出论文与重标定双口径） |
| `tools/evaluate_a009.py` | UFP 评测（落盘 `run/audio/{i:02d}_protected.wav`，含 PESQ/CER/STOI/WER/SECS/RTC + `--thresholds`） |
| `tools/calibrate_asv_thresholds.py` | 在 LibriSpeech 上标定 5 个 ASV 的精确 EER 与阈值（解决 X-Vector 0.9379 退化） |
| `tools/mos_proxy.py` | DNSMOS P.835 代理（支持 `--wav`/`--manifest`/`--dir`） |
| `tools/tts_finetune.py` | 微调脚本（LJSpeech 数据集 + Coqui 配置；已修 min/max_text_len、NaN、注释 JSON） |
| `src/plugins/a009/paper_align.py` | **论文对齐模式**：U(0,1) 初始化、时序增广、Lfea+λLper、‖δ‖∞≤ε 投影、FreqSmoother、满帧平铺；`E2E_A009_ALIGN=paper` 启用 |
| `deploy/run_a009_real_ufp.sh` | 真实 UFP 端到端一键流水线（标定 → UFP 训练与落盘 → 6 TTS 克隆 → 5 ASV SPR/DPR + DNSMOS） |
| `tools/screen_aligned_samples.py` + `gen_clones_for_screen.py` + `build_screen_texts.py` | 论文式“6 TTS 对齐”筛选（两段式，跨 venv） |

### 3.4 已出结果（链路验证）

- **筛选**：108 候选 → **100 入选**（6/6 全过仅 **1** 条，mean_sim≈0.43）→ `librispeech_spk4446_aligned100.jsonl`（70/30，带 align_pass/align_sim）；
- **SPR/DPR**（n=30，6 TTS × 5 ASV，`results/spr_dpr_aligned100.json`）按 ASV 平均：
  - ECAPA 0.722/0.717、X-Vector 1.000/1.000、ResNet 0.794/0.717、Cam++ 0.739/0.667、ERes2Net 0.822/0.806；
- **DNSMOS**：受保护替身 OVL **2.315**（SIG 3.478 / BAK 2.240）vs 原始 **3.688**。

> ⚠️ 受保护音频是“原音 + 10 dB 噪声”的**替身**，不是真实 UFP；上表只证明评测链正确，**不是论文数值**。
> 已在服务器完成 5 个 ASV 的实测 EER 标定（`results/asv_thresholds_calibrated.json`，LibriSpeech 115 条均长 4.54s、166 正 + 166 负对）：
> - `ecapa`: 论文 `0.2922` → 实测 `0.3706`（EER 0.60%，pos `0.630±0.118` / neg `0.093±0.093`）
> - `xvector`: 论文 `0.9379` → 实测 `0.9364`（EER 5.42%，pos `0.959±0.015` / neg `0.891±0.029`）——**澄清**：并非阈值量纲不适配，而是 SpeechBrain X-Vector 余弦带极窄，30-epoch 克隆音保真度本身低于 0.9364
> - `resnet`: 论文 `0.3136` → 实测 `0.3689`（EER 1.21%）
> - `campplus`: 论文 `0.3770` → 实测 `0.4007`（EER 1.81%）
> - `eres2net`: 论文 `0.3950` → 实测 `0.3967`（EER 1.21%）

### 3.5 缺口

1. **真实 UFP 未跑**（跑一次约 1–2 h CPU，替换替身后才有论文数值；一键脚本 `deploy/run_a009_real_ufp.sh` 已就绪）；
2. 6/6 对齐率低 → 需更长微调或更多训练数据（也解释了 X-Vector 恒 1.0）。
   （Table 7 英/中/法三语数据现已全部就绪 ✅）

---

## 4. a090（Voice Anonymization for Code-Switching，Interspeech 2025）

### 4.1 论文要点

- 数据：**SEAME**（LDC2015S04，付费）、**Bangor MIAMI**（需注册）；VPC 的 LibriSpeech/VCTK 做 Table 2；
- 系统：B2（信号处理）、SSL（自监督）、**GANmulti**（本仓库 `speaker-anonymization`）；
- 指标：**EER**（VPC ASV）+ **MER/PER**（Whisper-large-v3）。

### 4.2 已就绪

| 项 | 状态 |
|---|---|
| `/opt/e2e-a090-venv` | ✅ torch 2.3+cpu、espnet、speechbrain 1.0.0、resampy、openai-whisper |
| IMS-Toucan 代码（commit `dab8fe9`） | ✅ 解压在 `anonymization/modules/tts/IMSToucan` |
| 权重 | ✅ ToucanTTS_Meta 200.8 M、Vocoder 124.8 M、embedding_gan 1.3 M、asv_orig 70.5 M、ECAPA、Whisper(.pt) |
| espeak-ng | ✅ 1.50 |
| ASR shim | ✅ `tools/a090_asr_shim.py` 用本地 `large-v3.pt` 顶替 HF（省 3 G），懒加载+释放防 OOM |
| 两段式 pipeline | ✅ `a090_precompute_asr.py`（只跑 whisper）+ `A090_SKIP_ASR=1 run_a090_anon.py`（只跑 Toucan） |
| 最小 VPC 数据 | ✅ `tools/build_a090_mini_vpc.py`（已修 `target`/`nontarget` 标签与 VCTK `common`/`diverse` 目录，消除 `EER=NaN` 根因） |
| 真实 VPC Kaldi 组织器 | ✅ `tools/build_a090_vpc_kaldi.py`（支持 VCTK 44,455 wav + LibriSpeech，VPC 2022/2024 说话人划分 + `common`/`diverse`/`_all` + `--validate` 不变量校验） |
| B2 基线（McAdams） | ✅ `tools/a090_b2_baseline.py`（零权重纯信号处理 LPC 极点偏移，输出 `formatted_data/b2` 与 GANmulti 同口径评测） |
| 匿名化 | ✅ 跑通，产出 `results/vpc/formatted_data/ims_sttts` |
| 评测启动器与配置 | ✅ `tools/run_a090_eval.py`（注入本地 Whisper shim + `--step asv\|asr` 两段防 OOM）+ `deploy/a090_eval_vpc.yaml` |
| 自写评测 | ✅ `tools/a090_eval.py`（sim/WER 冒烟）、`tools/a090_eval_eer.py`（已修 `fpr >= fnr` EER 公式、`target`/`nontarget` 解析、说话人均值 enroll embedding 缓存、VCTK 支持与 JSON 输出） |

### 4.3 缺口

1. **SEAME（LDC2015S04）授权**（付费语料库，当前唯一硬数据缺口）；
2. **Bangor MIAMI（Table 3 西英混说）已就绪 ✅**：
   - 41 组人工标注双声道录音（去除 12 份 TalkBank ASR 占位 `.cha`）已通过未改动上游 `prepare_miami.py` 全部切分拼接（`Index Out Of Bounds: 0`）；
   - 输出于 `/opt/e2e/third_party/data/miami/kaldi/`（34 说话人：24F/10M，`miami-{en,es,cs}_test_{enrolls,trials_f,trials_m}` 共 9 个目录全部就绪）；
   - 西英词级语种识别模型 `sagorsarker/codeswitch-spaeng-lid-lince` 已缓存至服务器离线 HF 缓存；
3. **VCTK + LibriSpeech VPC Kaldi 已在服务器构建并通过校验 ✅**：
   - 全量协议版 `/opt/e2e/third_party/data/vpc_data`（VCTK dev/test 各 15F+15M 官方说话人，各 300 enrolls + ~690 common + ~11,200 diverse；LibriSpeech dev/test 各 15F+15M 互斥说话人，来自 `train-clean-100`，`ALL VALIDATED`）；
   - CPU 快速版 `/opt/e2e/third_party/data/vpc_data_fast`（各 5F+5M，50 enrolls + 25 common + 50 diverse，`ALL VALIDATED`）；
   - 原 mini 备份在 `vpc_data_mini_bak`；
4. **SSL 基线**代码与权重（B2 与 GANmulti 均已就绪）；
5. 待放行后执行真实 VPC（Table 2）与 MIAMI（Table 3）的 B2 / GANmulti 匿名化与 `run_a090_eval.py` 评测。

---

## 5. 关键决策与“严格性”清单

| 决策 | 原因 |
|---|---|
| a001 用全量 LibriTTS 80/20（6,647 测试） | 论文协议；但 CPU 跑不完，只能抽样或租 GPU |
| a009 单说话人用 test-clean spk4446 | 论文写 “test-clean-100”（LibriSpeech 无此子集）；按时长分布 4.45 s ≈ 论文 4.94 s，比 train-clean-100（8.83 s）更接近 |
| a009 ASV 用 VoxCeleb 版 Cam++/ERes2Net | 论文 Table 3 的 Train Set 是 VoxCeleb；官方发布的 200k 中文版在英文上阈值失效 |
| a009 加 `paper_align` 开关 | 上游 Enkidu 与论文有 5 处算法差异（初始化/时序增广/损失符号/范数约束/平滑），用 monkeypatch 对齐，不动上游 |
| a090 用 ASR shim + 两段式 | 15 GB 内存下 whisper+Toucan 同时常驻会 OOM（实测被杀 12.5 GB） |
| a090 最小 VPC 数据 | SEAME/MIAMI 不可得，先用 toy 数据验证 pipeline/评测代码 |

### 与论文的已知偏差（报告需注明）

1. a009：用 VoxCeleb 版 Cam++/ERes2Net（非论文同款）；YourTTS 用 config 补丁才加载成功；6/6 对齐率低；
2. a009 的 SPR/DPR 数值来自“噪声替身”，非真实 UFP；
3. a090：数据缺失；EER=NaN；VCTK 下载中；
4. a001：全量评测未跑（GPU）。

---

## 6. 运行状态与续跑

- 当前**无长任务运行**；VCTK 已下载解压完毕（`data/src/vctk`，44,455 条 wav）。
- a009 训练日志：`results/tts_ft30_*.log`；筛选：`results/a009_screen108.log`；SPR/DPR：`results/a009_sprdpr.log`。
- a090 日志：`results/a090_mini_pipeline.log`、`a090_asr_precompute.log`、`a090_eval_mini.log`、`vctk_dl2.log`。

### 常用命令

```bash
# a001 环境自检 & GSV 克隆 dry-run
HF_HUB_OFFLINE=1 /opt/e2e-venv/bin/python tools/check_env.py
HF_HUB_OFFLINE=1 /opt/e2e-venv/bin/python tools/clone_tts.py --tts gsv --run results/runs/<run> --dry-run

# a009 标定 5 ASV 阈值（解决 X-Vector 0.9379 退化）
HF_HUB_OFFLINE=1 /opt/e2e-venv/bin/python tools/calibrate_asv_thresholds.py \
  --asv ecapa,xvector,resnet,campplus,eres2net --pairs 200 --out results/asv_thresholds_calibrated.json

# a009 真实 UFP 端到端一键流水线（需用户放行）
bash deploy/run_a009_real_ufp.sh paper 40

# a090 组织真实 VPC Kaldi（VCTK + LibriSpeech）并校验
/opt/e2e-a090-venv/bin/python tools/build_a090_vpc_kaldi.py \
  --out /opt/e2e/third_party/data/vpc_data --spks-per-gender 5 --enroll-utts 5 --max-common 5 --max-diverse 10
# （完整协议加 --full）

# a090 B2 基线（纯 CPU 秒级）+ 两段式评测（ASV 与 Whisper 分进程防 OOM）
/opt/e2e-a090-venv/bin/python tools/a090_b2_baseline.py \
  --vpc-data /opt/e2e/third_party/data/vpc_data --out-formatted /opt/e2e/third_party/results/vpc/formatted_data/b2
/opt/e2e-a090-venv/bin/python tools/run_a090_eval.py \
  --config /opt/e2e-repro/deploy/a090_eval_vpc.yaml --step asv --eval-data-dir /opt/e2e/third_party/results/vpc/formatted_data/b2
/opt/e2e-a090-venv/bin/python tools/run_a090_eval.py \
  --config /opt/e2e-repro/deploy/a090_eval_vpc.yaml --step asr --eval-data-dir /opt/e2e/third_party/results/vpc/formatted_data/b2

# a090 GANmulti 两段式匿名化 + 评测
HF_HUB_OFFLINE=1 /opt/e2e-venv/bin/python tools/a090_precompute_asr.py --config anon/anon_ims_sttts_vpc.yaml
A090_SKIP_ASR=1 /opt/e2e-a090-venv/bin/python tools/run_a090_anon.py --config anon/anon_ims_sttts_vpc.yaml
/opt/e2e-a090-venv/bin/python tools/run_a090_eval.py --config /opt/e2e-repro/deploy/a090_eval_vpc.yaml --step asv
/opt/e2e-a090-venv/bin/python tools/run_a090_eval.py --config /opt/e2e-repro/deploy/a090_eval_vpc.yaml --step asr
```

---

## 7. 踩过的坑（交接必读）

1. **OOM**：whisper-large-v3 + Toucan 同时常驻 ≈12.5 G 被杀 → 两段式 + 懒加载释放 + `MALLOC_TRIM_THRESHOLD_`；
2. **your_tts**：三个 TTS 版本都 `emb_l` [3,4] vs [0,4] → 根因是 config 缺 `language_ids_file`（不是版本问题）；
3. **TTS 配置**：tacotron2-DCA 的 `min/max_text_len/audio_len` 为 None → TypeError；config.json 带 `//` 注释 → 需宽松 JSON；NaN 字面量 → 需清洗；
4. **a090 路径**：`root_dir: ..` 要求 data/models/results 在 repo 父目录；speechbrain 的 `pretrained_path` 要改本地，否则联网失败；
5. **a090 VCTK 拆分**：`vctk_*_trials_*_all` 需要 `common/diverse` 目录；`prepare_evaluation_data` 还要 `enrolls`/`trials`/`utt2dur` 文件；
6. **modelscope 依赖**：会把 `huggingface_hub` 升到 2.x 搞崩 transformers/speechbrain → 锁 `0.24.7` + `datasets 2.21.0`；
7. **服务器网络**：OpenSLR 0.5 MB/s、datashare 不通；能用的是 hf-mirror（8–9 MB/s）；本机 Windows 直连 10–11 MB/s，大文件走“本机下载 + 上传（10 MB/s）”。
8. **SSH**：paramiko 输出遇到 tqdm 会 UnicodeDecodeError → 用 `.deploy/sshcmd.py`（bytes 直写）；后台命令用 `setsid nohup ... < /dev/null &`，别用 `&& ... &`（之后的命令会在原 cwd 执行）。

---

## 8. 下一步建议（按价值排序）

1. **a009 真实 UFP**（1–2 h）→ 替换替身，SPR/DPR/MOS 才有意义；
2. **a090 VPC 数据组织**（VCTK 已就绪）→ kaldi（含 trials）→ 两段式 pipeline → `run_evaluation.py` 出真实 EER/MER；
3. **a001 租 4090** → 全量 6,647 条评测（181 h，约 550–720 元）；
4. CommonVoice token（a009 Table 7）；
5. a090 SEAME/MIAMI（授权）与 B2/SSL 基线。
