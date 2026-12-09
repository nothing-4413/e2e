# E2E-VGuard 复现（a001）· 语音反克隆主动防御

> 课程：语音识别与合成 · 大作业（开源三篇：**a001 / a009 / a090**）
> 论文：**E2E-VGuard: Adversarial Prevention for Production LLM-based End-to-End Speech Synthesis**（NeurIPS 2025，[arXiv:2511.07099](https://arxiv.org/abs/2511.07099)）
> 官方仓库：[wxzyd123/E2E-VGuard](https://github.com/wxzyd123/E2E-VGuard)（`third_party/` 下拉取，pin 到 `f303c1d`）
> 本仓库：`https://github.com/nothing-4413/e2e`

一句话：给一段语音加上**人耳几乎听不出**的对抗扰动，使得攻击者拿它去做"ASR 转写 + TTS 克隆"时，
**音色被破坏（SIM↓）**、**发音被破坏（WER↑）**。本仓库只做**推理 + 评测 + 前端**，不做训练（课程要求）。

## 0. 三篇的落地状态

仓库按"一份框架 + 三个插件"组织，**本篇（a001）已完成推理链路与评测**，另两篇按同一适配器接口预留：

| slug | 论文 | 类型 | 能力集 | 状态 |
| --- | --- | --- | --- | --- |
| **a001** | E2E-VGuard（NeurIPS 2025） | 对抗扰动（音色+发音） | `protect` | ✅ 推理/评测/前端/加分项已跑通 |
| a009 | Enkidu（ACM MM 2025） | 通用频域扰动 | `protect` | ⬜ 待接入（`src/plugins/a009/`） |
| a090 | Voice Anonymization for Code-Switching（Interspeech 2025） | 重合成匿名化 | `protect` | ⬜ 待接入（`src/plugins/a090/`） |

新增一篇只需实现 `src/plugins/<slug>/adapter.py` 的 `protect()/fingerprint()/describe()`，
前端下拉框自动出现；`/api/*` 与 `results/runs/` 口径共用，不需要改后端。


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

`python tasks.py pull-weights` 会自动下载并写 `weights/manifest.json`（sha256）；
`python tools/check_weights.py` 校验。**VITS 那份不在 HF/GitHub，只有 Google Drive**——这是本项目唯一需要手动/代理的权重。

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
| Table 1 的 **SNR**（18.523 UT / 20.470 T） | ✅ | 不需要下游 TTS；本机 5.8 s 样例跑出 19.192 dB，与作者提供的受保护样例 19.221 dB 差 0.03 dB |
| Table 1 的 **PESQ**（1.949 / 2.324） | ❌ | 官方 `pesq` 是 C 扩展，本机无 MSVC Build Tools；改用 STOI 作为可感知性佐证（D015） |
| Table 4 消融的 SNR | ✅ | 同上 |
| Table 1 的 WER / SIM 六列 | ❌ | 需微调 6 个 TTS（课程明确"无需训练"） |
| Table 2 零样本 7 模型 | ⚠️ 部分 | 本地只跑得动零样本单列 |
| Table 5 增广鲁棒性 | ⚠️ 部分 | 只做 ASR 侧的"保护存活率" |
| Table 10/11 主观 MOS | ❌ | 无被试 |

## 5. 命令表

| 命令 | 作用 |
| --- | --- |
| `python tasks.py setup` | 装依赖 + 建 `checkpoints` junction + 拉权重 |
| `python tasks.py pull-weights` | 只拉权重并校验 sha256 |
| `python tasks.py demo` | 单条冒烟（保护 + 指标 + ASR 前后转写） |
| `python tasks.py eval --exp paper_table --limit 3` | 论文对齐实验，落 `results/runs/` |
| `python tasks.py ablation` | Table 4 的不可感知性列 |
| `python tasks.py matrix` | 信道矩阵（加分项 L2） |
| `python tasks.py serve` | FastAPI + 前端 |
| `python tasks.py test` | 单测 |
| `python tasks.py parity` | 与冻结基线比容差 |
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
