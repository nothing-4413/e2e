# 三篇语音反克隆 / 匿名化复现（a001 · a009 · a090）

> 课程：语音识别与合成 · 大作业（开源三篇：**a001 / a009 / a090**）
> 本仓库：`https://github.com/nothing-4413/e2e`

三篇都是"**给音频做主动保护**"，但机制完全不同，所以指标口径不能共用：

| | a001 E2E-VGuard | a009 Enkidu | a090（本文） |
| --- | --- | --- | --- |
| 做法 | 逐条对抗扰动（波形域 ℓ∞） | 通用频域扰动 UFP（STFT 域） | 重合成匿名化（ASR→GAN→TTS） |
| 时效 | RTF≈79（不可实时） | **RTC≈1.5e-3（可实时）** | 慢（ASR+TTS 级联） |
| 论文 | NeurIPS 2025，[arXiv:2511.07099](https://arxiv.org/abs/2511.07099) | ACM MM 2025，[arXiv:2507.12932](https://arxiv.org/abs/2507.12932) | Interspeech 2025（`meyer25_interspeech`） |
| 状态 | ✅ 推理/评测/前端 | ✅ 推理/评测/前端 | ⚠️ 仅论文卡 + 可执行性核查 |

## 0. 三篇的落地状态

| slug | 论文 | 类型 | 能力集 | 状态 |
| --- | --- | --- | --- | --- |
| **a001** | E2E-VGuard（NeurIPS 2025） | 逐条对抗扰动（音色+发音） | `protect` | ✅ 推理/评测/前端/加分项已跑通；LibriTTS 24 kHz **n=20**：SNR 16.47 dB / STOI 0.885（官方样例 19.19 dB 与作者差 0.03 dB） |
| **a009** | Enkidu（ACM MM 2025） | 通用频域扰动 UFP（实时） | `protect` | ✅ 推理/评测/前端已跑通；单说话人 70/30 **拒绝率 70%**、STOI 0.79、RTC 热态 0.4 ms/5.6 s |
| **a090** | Code-Switching Voice Anonymization（Interspeech 2025） | 重合成匿名化 | `protect` | ✅ **单文件已跑通（纯 CPU）**：3.3 s 音频 77 s，原音 vs 匿名音 ECAPA 余弦 **0.173**（<0.7）、WER 0.0–0.25；混说走 `E2E_A090_LANG=cs`。评测表仍不可复现（SEAME/MIAMI 授权 + 半知情 ASV 需训练） |

三篇都按 `src/plugins/<slug>/adapter.py` 接入，前端下拉框切换，后端 `/api/*` 共用一个入口：

```bash
python tasks.py serve        # 浏览器 http://127.0.0.1:8000，模型下拉框可选 a001 / a009 / a090
```


---

## 1. 快速开始（Windows，已实测环境）

```powershell
# 0) 拿到代码（官方实现不在本仓库里，setup 时按固定 commit 拉取）
git clone https://github.com/nothing-4413/e2e.git
cd e2e

# 1) 装依赖（Python 3.10 嵌入式 + torch 2.3.0+cu121）
python tasks.py setup

# 2) 单条冒烟：保护官方样例并打印 SNR/PESQ/STOI/ASR 前后转写
python tasks.py demo

# 3) 起服务（浏览器打开 http://127.0.0.1:8000）
python tasks.py serve
```

Linux / macOS：

```bash
make setup && make demo && make serve
```

> `make` 只是 `python tasks.py` 的薄封装（Windows 无 make，**唯一入口是 tasks.py**）。

### 环境要求

| 项 | 要求 | 说明 |
| --- | --- | --- |
| OS | Windows 10/11 或 Ubuntu 20.04 | 上游在 Ubuntu 20.04 + conda py3.10 上测试 |
| Python | **3.10**（3.11 也可） | 上游依赖 `numpy==1.23.5`、`numba==0.56.4` 只支持 ≤3.10 |
| GPU | ≥8 GB 显存，CUDA 12.x 驱动 | 500 步反传需要 CUDA；CPU 可跑但慢 10× 以上 |
| ffmpeg | 任意静态版 | MP3/AAC/Opus 模拟与 Whisper 读取都需要 |

## 2. 权重（不进 Git）

| 权重 | 来源 | 大小 |
| --- | --- | --- |
| VITS `pretrained_ljs.pth` | Google Drive（论文 README 指定） | 139 MB |
| GPT-SoVITS `s2G2333k.pth` + `s1bert…ckpt` | HF `lj1995/GPT-SoVITS` | 106 + 155 MB |
| StyleTTS2 `epochs_2nd_00020.pth` | HF `yl4579/StyleTTS2-LibriTTS` | 736 MB |
| CosyVoice CAM++ `campplus.onnx` | HF `FunAudioLLM/CosyVoice-300M` | 27 MB |
| WavLM-base-plus | HF `microsoft/wavlm-base-plus` | 360 MB |
| wav2vec2-base-960h（目标 ASR） | HF `facebook/wav2vec2-base-960h` | 360 MB |
| ECAPA-TDNN（声纹，论文 SIM/SECS） | HF `speechbrain/spkrec-ecapa-voxceleb` | 85 MB |
| X-Vector / ResNet ASV | HF `speechbrain/spkrec-{xvect,resnet}-voxceleb` | 16 + 59 MB |
| Cam++ / ERes2Net ASV（a009 Table 2） | ModelScope `iic/speech_{campplus,eres2net}_sv_zh-cn_16k-common` | 27 + 211 MB |
| Whisper base / large-v3 | OpenAI / HF `openai/whisper-large-v3` | 139 MB / 2.9 GB |
| **a090** ToucanTTS / Vocoder / Aligner / embedding_gan | HF `Flux9665/ToucanTTS` | 191 / 119 / 162 / 1.2 MB |
| XTTS-v2（a001 Table 2 单列，可选） | HF `coqui/XTTS-v2` | 1.87 GB |

`python tasks.py pull-weights` 会自动下载并写 `weights/manifest.json`（sha256）；
`python tools/check_weights.py` 校验（覆盖上面全部 30 项）。
`tools/download_data.py --group data|weights` 下数据集与权重；ModelScope 的 ASV 用 `tools/fetch_extra.py`。
**VITS 那份不在 HF/GitHub，只有 Google Drive**——这是本项目唯一需要手动/代理的权重。

## 3. 架构

```
┌────────────────────────────────────────────────────────────┐
│ app/frontend/index.html   一页五步：上传 → 保护 → 试听+指标   │
│                            → 发音证据 → 攻击/信道模拟        │
└───────────────┬────────────────────────────────────────────┘
                │ HTTP
┌───────────────▼────────────────────────────────────────────┐
│ app/backend/main.py (FastAPI)                              │
│ /health /api/models /api/attacks /api/protect /api/attack   │
│ /api/transcribe /api/metrics                               │
└───────────────┬────────────────────────────────────────────┘
                │
┌───────────────▼────────────────────────────────────────────┐
│ src/plugins/a001/adapter.py   统一接口 + 种子 + 落盘         │
│   └─ compat.py   上游 import 垫片（nemo/GSV/StyleTTS2 加载）│
│        └─ third_party/E2E-VGuard   ← 官方实现，零修改        │
│ src/core/{config,io,seeds,metrics,attacks,runner}.py         │
└───────────────┬────────────────────────────────────────────┘
                │
        checkpoints/  data/  results/runs/
```

**关键设计**：官方 `E2E_VGuard.py` / `masker.py` **一行不改**，所有"跑不起来"的问题都在
`src/plugins/a001/compat.py` 里用垫片解决（逐条登记在 `papers/a001/repro.md` D008–D011）。
这样既能证明"方法正确复现"，又能让它在 Windows + 8 GB 显存上真的跑起来。

## 4. 论文数字 vs 本组数字

见 [`papers/a001/repro.md`](papers/a001/repro.md) §2（对齐表）与 §5（未复现清单）。摘要：

| 论文表 | 能否复现 | 说明 |
| --- | --- | --- |
| Table 1 的 **SNR**（18.523 UT / 20.470 T） | ✅ | 不需要下游 TTS。官方 5.8 s 样例 19.192 dB（与作者发布的受保护样例 19.221 差 0.03 dB）；LibriTTS 24 kHz **多说话人 n=20 均值 16.47 dB**（低 2.06 dB，主因是子集电平偏低 + 一条轻声样本，剔除后 17.26） |
| Table 1 的 **PESQ**（1.949 / 2.324） | ❌ | 官方 `pesq` 是 C 扩展，本机无 MSVC Build Tools；改用 STOI 作为可感知性佐证（D015） |
| Table 4 消融的 SNR | ✅ | 同上 |
| Table 1 的 WER / SIM 六列 | ❌ | 需微调 6 个 TTS（课程明确"无需训练"） |
| Table 2 零样本 7 模型 | ⚠️ 1/7 列 | **GSV 已跑通**（`tools/clone_tts.py --tts gsv`，直接调上游 `api.get_tts_wav`）：同一条 5.97 s 样例，从原音克隆 SIM=**0.447** / WER=0.0，从受保护音频克隆 SIM=**0.142** / WER=0.0（音色 −68%、内容不变）。另有 IMS-Toucan 后端（SIM 0.20 / WER 0.0） |
| Table 5 增广鲁棒性 | ⚠️ 部分 | 只做 ASR 侧的"保护存活率" |
| Table 10/11 主观 MOS | ❌ | 无被试 |

### 4.1 a009 Enkidu（详见 [`papers/a009/repro.md`](papers/a009/repro.md)）

| 论文 | 能否复现 | 本组数值 |
| --- | --- | --- |
| Figure 3a **RTC**（GPU <0.0006 / CPU <0.001） | ✅ | 60 s 音频 GPU **0.00153**、CPU **0.0031**（每次调用约 79 ms 固定开销，短音频被常数支配） |
| Table 2 **SPR**（ECAPA 100%） | ⚠️ 代理 | 域内（训练说话人）**60%** reject、SECS 0.229 < 阈值 0.2922；跨说话人 SECS 0.534 → 0% |
| Table 4 噪声档位趋势 | ✅ | 0.1→1.0：SECS 0.764→0.250、STOI 0.958→0.654 |
| STOI（0.71） | ✅ | **0.829**（noise 0.4） |
| WER（0.00%） | ❌ | **29.2%**：Whisper base + 跨说话人 UFP（论文是 large-v3 + 同说话人） |

### 4.2 a090（单文件已跑通，评测表不可复现）

| 项 | 结果 |
| --- | --- |
| 单条 wav → 匿名化 wav | ✅ 纯 CPU；3.28 s 输入 → 2.34 s 输出，全链路 **77 s**（加载 26 + Whisper-large-v3 46 + TTS 4.5） |
| 原音 vs 匿名音 ECAPA 余弦 | **0.173**（阈值 0.7）→ 音色确实换掉 |
| 内容保留 | Whisper 回写 WER **0.00–0.25**（同一条样例两次跑分别 0.0 / 0.25） |
| 混说 | `E2E_A090_LANG=cs` 走 `AnonCSFastSpeech2`，中英逐词语言，示例 `results/a090_smoke/tts_cs_probe.wav` |
| Table 2/3/4（EER/MER/CSP） | ❌ SEAME/MIAMI 需授权 + 半知情 ASV 需训练 → 只能写"不可复现 + 原因" |

实测命令：

```powershell
.\.py310\python.exe tools\a090_smoke.py `
  --input third_party\E2E-VGuard\data\speakers_database\librispeech_p1089-134686-0001.wav `
  --out results\a090_smoke\anon.wav
```

## 5. 命令表

| 命令 | 作用 |
| --- | --- |
| `python tools/evaluate_a009.py --manifest librispeech_train100_spk4014_n100 --train 70 --test 30 --steps 40` | a009：训练 UFP + 评测（RTC/STOI/WER/SECS/档位扫描），单说话人 70/30 |
| `python tools/a090_smoke.py --input x.wav --out y.wav` | a090：单条 wav 匿名化（CPU，约 1–2 分钟） |
| `python tools/recover_run.py --run results/runs/<dir> --manifest <name>` | 从崩溃 run 的 `stdout.log` 抢救逐样本指标 |
| `python tools/clone_tts.py --orig x.wav --protected x_protected.wav` | Table 2 协议：用受保护音频零样本克隆，量 WER/SIM |
| `python tools/check_env.py` | 环境自检（torch/cuda/ffmpeg/PESQ/espeak/数据/权重） |
| `python tools/fetch_arctic.py` | 下 CMU ARCTIC 6 个说话人（Figure 4a 用） |
| `python tools/build_split.py --src data/src/LibriTTS/test-clean --min-dur 4 --max-dur 8 --stride 60 --n 20 --out libritts_4to8s_n20` | 按论文口径造 manifest |
| `python tasks.py setup` | 装依赖 + 建 `checkpoints` junction + 拉权重 |
| `python tasks.py pull-weights` | 只拉权重并校验 sha256 |
| `python tasks.py demo` | 单条冒烟（保护 + 指标 + ASR 前后转写） |
| `python tasks.py eval --exp paper_table --limit 3` | 论文对齐实验，落 `results/runs/` |
| `python tasks.py ablation` | Table 4 的不可感知性列 |
| `python tasks.py matrix` | 信道矩阵（加分项 L2） |
| `python tasks.py serve` | FastAPI + 前端 |
| `python tasks.py test` | 单测 |
| `python tasks.py parity` | 与冻结基线比容差 |

### 5.1 部署到华为云（详见 [`docs/deploy.md`](docs/deploy.md)）

```bash
# 在 ECS（Ubuntu 22.04）上，仓库已在 /opt/e2e
sudo bash deploy/install_docker.sh          # Docker + NVIDIA 容器运行时（含自检）
bash deploy/setup_app.sh                    # 上游仓库 + 权重 + 构建 + 启动 + 健康轮询
bash deploy/smoke.sh http://<EIP>:8000      # 部署后自检（对应验收三条判据）
```

CPU 机型：`CPU_ONLY=1 bash deploy/setup_app.sh`（a009 实时、a001 建议 20 步）。
国内直连 HF：`export HF_ENDPOINT=https://hf-mirror.com`；VITS 那份权重需从本机 `scp` 上传。
| `python tasks.py freeze --run results/runs/xxx` | 冻结基线 |

## 6. 目录

```
├─ papers/a001/{card,notes,repro}.md   # 论文卡 / 精读 / 对齐表 + 决策记录
├─ src/core/                           # 配置、IO、种子、指标、攻击、run 管理
├─ src/plugins/a001/                   # 适配器 + 上游兼容垫片 + 消融
├─ app/{backend,frontend}/             # 服务 + 单页界面
├─ tools/                              # 下载/校验/评测/manifest/PDF 抽取
├─ third_party/E2E-VGuard/             # 官方实现（`tasks.py upstream` 拉取，零修改）
├─ checkpoints/  data/  results/       # 权重（gitignore）/ 清单 / run
├─ docs/                               # 论文全文文本、报告、PPT
└─ docker/                             # 部署
```

## 7. 已知限制

1. **不做训练**：论文 Table 1 的 WER/SIM 需要微调 6 个 TTS，本仓库不覆盖（课程允许）。
2. **PESQ 算不了**：本机没有 MSVC，官方 `pesq` C 扩展编译不过；用 SNR + STOI 代替（`papers/a001/repro.md` D015）。
3. **8 GB 显存**：单条 >12 s 的音频需要切片（`chunk=8~12`），切片会削弱保护效果；500 步保护 5.8 s 音频约 7.7 min（RTF≈79）。
4. **目标 ASR 只支持 wav2vec2 系列**：NeMo（Conformer/CitriNet）未装。
5. **主观 MOS 未做**：论文 Table 10/11 无法复现。
6. **VITS 权重需代理**：Google Drive 直链，国内网络需自备代理。
7. **Windows 环境**：与论文 Ubuntu 环境的数值差异在 1e-6 量级，但 CUDA kernel 不同可能放大到 1e-4。
8. **华为云未实测**：`docs/deploy.md` 只有可执行步骤，没有公网 URL 与截图。

## 8. 本机实测记录（2026-12-09，RTX 4070 Laptop 8 GB）

```text
# /health
{"status":"ok","device":"cuda","models":[{"slug":"a001","fingerprint":"3e401cf6c64381af"}],
 "git_sha":"911fbaf","error":null,"uptime_s":53.2}

# /api/protect（官方样例 5.8 s，20 步，仅验证链路）
{"metrics":{"snr_db":19.0447,"pesq":null,"stoi":0.901,"elapsed_s":415.6,"rtf":71.13},
 "transcript":{"before":"by degrees both hepburn and coulston were introduced ...",
               "after":"trited retes cat earth black coses to on f more inproduce ..."}}

# 500 步完整跑（results/demo/2026-12-09T16-50-38/report.json）
ours  : SNR 19.192 dB / STOI 0.9029 / 459.5 s
author: SNR 19.221 dB / STOI 0.9023      ← 仓库自带的 *_protected.wav
```

`python tools/check_weights.py` → `ALL OK`；`python -m pytest -q tests` → `10 passed`；
`python tools/parity_check.py` → `PARITY OK`。

## 9. 引用与声明

```bibtex
@inproceedings{e2e-vguard,
  title={E2E-VGuard: Adversarial Prevention for Production LLM-based End-to-End Speech Synthesis},
  author={Zhang, Zhisheng and Wang, Derui and Mi, Yifan and Wu, Zhiyong and Gao, Jie and Cao, Yuxin and Ye, Kai and Xue, Minhui and Hao, Jie},
  booktitle={NeurIPS}, year={2025}
}
```

本仓库仅用于课程复现与学术研究。上游仓库**无 LICENSE 文件**，公开演示前需联系作者确认授权。
