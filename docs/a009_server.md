# a009（Enkidu）服务器复现前提清单

> 论文：`2507.12932v2`（ACM MM 2025）｜ 服务器：华为云 ECS `124.70.77.58`（8 vCPU / 15 GB / 无 GPU）
> 本项目要求：**严格按论文协议**、数据全量对齐、全部在 Linux 上跑；当前阶段只准备，不跑复现。

## 1. 论文协议（从 PDF 逐条摘出）

| 项 | 论文 |
|---|---|
| 数据 | "100 utterances from a single speaker within the **test-clean-100** subset of LibriSpeech"，时长 1.98–10.85 s，均值 4.94 s |
| 划分 | 训练比例 0.7：70 条优化 UFP，30 条评测 |
| UFP | noise level **0.4**、frame length **120**、Adam；部署时 **full-frame 平铺**（不平移、不掩蔽） |
| TTS（6） | Speedy-Speech / FastPitch / YourTTS / Glow-TTS / Tacotron2-DDC / Tacotron2-DCA（Coqui） |
| ASV（5） | ECAPA / X-Vector / ResNet（SpeechBrain）+ Cam++ / ERes2Net（3D-Speaker），阈值见 Table 3 |
| 指标 | SPR/DPR（Eq.4/5，需 TTS 克隆）、EER、RTC、STOI、CER/WER、MOS |

## 2. 数据（服务器现状）

| 项 | 状态 |
|---|---|
| LibriTTS（a001 用） | ✅ 100 条 4–8 s + 100 条 train-clean-100 抽样 |
| LibriSpeech **test-clean spk 4446**（a009 主数据集） | ✅ 100 条 flac，`data/src/LibriSpeech/test-clean/4446` |
| LibriSpeech **train-clean-100 全量**（说话人池/敏感性） | ✅ 28,539 条 flac，6.3 GB |
| **AISHELL-1**（Table 7 中文列） | ✅ 15.6 GB 已解包；单说话人 **S0002（365 条）**，抽 100 条 → `aishell_n100`（70/30，sha `a21709b3`） |
| CommonVoice（法语） | ⏸ HF 上是 gated 仓库，需授权 token，待确认 |
| manifest | ✅ `librispeech_spk4446_n100`（70/30）、`librispeech_train100_spk4014_n100` |
| AISHELL / CommonVoice（Table 7 跨数据集） | ❌ 未下载（可选） |

**注意**：论文写的 "test-clean-100" 在 LibriSpeech 里不存在。按**时长分布**判断，test-clean 的单说话人
（spk 4446：1.79–12.44 s，均值 4.45 s）比 train-clean-100（spk 4014：1.86–16.66 s，均值 8.83 s）更接近
论文的 1.98–10.85 / 4.94 s，所以**主实验用 spk4446**，spk4014 作为敏感性分析。

## 3. 环境

| 组件 | 位置 | 状态 |
|---|---|---|
| 主 venv（torch 2.3.0+cpu / transformers 4.44.2 / speechbrain / whisper） | `/opt/e2e-venv` | ✅ |
| PESQ（Linux 编译） | `/opt/e2e-venv` | ✅ 实测样例 4.644 |
| Whisper **large-v3**（论文 WER 口径） | `checkpoints/whisper/large-v3.pt` | ✅ 3,087,371,615 字节（与本地一致） |
| ECAPA / X-Vector / ResNet | `checkpoints/ecapa`、`checkpoints/asv/{xvect,resnet}` | ✅ 离线加载通过（X-Vector 需把 `hyperparams.yaml` 的 `pretrained_path` 指向本地目录） |
| Cam++ / ERes2Net 权重 | `checkpoints/asv/{campplus,eres2net}` | ✅ 权重就位；❌ 缺 ModelScope/FunASR 推理类 |
| **TTS venv（coqui-tts + 6 个模型）** | `/opt/e2e-tts-venv` | ⏳ 安装中 |

## 4. 代码

| 文件 | 作用 | 状态 |
|---|---|---|
| `src/core/asv.py` | 多 ASV 后端（ecapa/xvector/resnet 已实现；campplus/eres2net 待接） | ✅ |
| `tools/evaluate_a009.py --asv ...` | 每 ASV 的 SECS/拒绝率（**代理，不是 SPR**） | ✅ |
| `tools/tts_clone.py` | 6 个 TTS 的克隆封装（YourTTS 零样本；其余 5 个需在受害者上微调） | ✅ 代码就绪 |
| `tools/spr_dpr.py` | **Eq.4/5 的 SPR/DPR**（TTS 克隆 + ASV 验证） | ✅ 代码就绪（未跑） |
| `src/plugins/a009/adapter.py` | UFP 训练/叠加；尾帧全覆盖、RTC 同步/预热、缓存键含 manifest | ✅ |

## 5. 与论文仍不一致、需要在报告里声明的点

1. **δ 初始化**：论文 Alg.1 是 `U(0,1)`，上游代码是 `randn`；
2. **时序增广**：论文 Alg.1 有 `TemporalAugmentation`，上游是死代码且 `random_offset=False`；
3. **损失**：论文 `L = Lfea + λ·Lper`，上游 `1 − MSE + 0.1·Lper`（符号相反）；
4. **范数约束**：论文 Eq.11 有 `‖δ‖≤ε`，上游没有；
5. **平滑**：论文 `FreqSmoother` 对 δ 做滑动平均，上游用 Wiener 过滤整张谱；
6. **K（迭代步数）**：论文未给，上游默认 40；
7. **TTS 克隆方式**：5 个 LJSpeech 单说话人模型不能零样本克隆，论文应是先在受害者 70 条上微调。

## 6. 准备阶段的自检命令（不跑复现）

```bash
# ASV 是否可加载
HF_HUB_OFFLINE=1 /opt/e2e-venv/bin/python -c "from src.core.asv import available; print(available('cpu'))"

# TTS 环境与 6 个模型
E2E_TTS_MODELS=/opt/e2e-repro/.cache/tts_models /opt/e2e-tts-venv/bin/python tools/tts_clone.py --check

# SPR/DPR 工具的计划输出（dry-run）
/opt/e2e-venv/bin/python tools/spr_dpr.py --manifest librispeech_spk4446_n100 \
  --protected results/runs/<run>/audio --tts your_tts --asv ecapa,xvector,resnet --dry-run
```
