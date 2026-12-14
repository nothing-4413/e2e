# a090 服务器复现前提（Interspeech 2025 code-switching anonymization）

> 论文：*First Steps Towards Voice Anonymization for Code-Switching Speech*
> （Sarina Meyer, Ekaterina Kolos, Ngoc Thang Vu；Interspeech 2025）
> 服务器：华为云 ECS，8 vCPU / 15 GB / 无 GPU，Ubuntu 22.04，Python 3.10

## 1. 论文协议

| 项 | 内容 |
|---|---|
| 数据 | **SEAME**（中英，LDC2015S04）、**Bangor MIAMI**（西英）；另用 **VPC** 的 LibriSpeech/VCTK 做对照（Table 2） |
| 语言设置 | EN / ZH(ES) / **CS**（句内 code-switching） |
| 系统 | **B2**（信号处理基线）、**SSL**（自监督）、**GANmulti**（多语种匿名化，本仓库 `speaker-anonymization`） |
| 指标 | **EER**（隐私，VPC ASV）+ **MER/PER**（效用，Whisper-large-v3） |
| 模型 | `embedding_gan.pt`（GAN）、`ToucanTTS_Meta.pt`（TTS）、`Vocoder.pt`、`asv_orig`（VPC2024 ASV） |

## 2. 环境（已完成）

| 组件 | 位置 / 版本 |
|---|---|
| 专用 venv | `/opt/e2e-a090-venv`（torch 2.3.0+cpu、transformers、espnet、speechbrain **1.0.0**、openai-whisper 20250625） |
| 额外补丁 | `resampy`（requirements 漏了）；speechbrain 需锁 1.0.0（新版与 torch 2.3 不兼容） |
| 文本前端 | `espeak-ng` 1.50 |
| IMS-Toucan 代码 | submodule commit `dab8fe9`（分支 `MassiveScaleToucan`），解压在 `anonymization/modules/tts/IMSToucan` |
| 权重 | `/opt/e2e/checkpoints/a090/{ToucanTTS_Meta.pt,Vocoder.pt,embedding_gan.pt}` + `asv_orig/exp/asv_orig`（speechbrain 模型） |
| ECAPA | `/opt/e2e/checkpoints/a090/spkrec-ecapa-voxceleb`（`hyperparams.yaml` 的 `pretrained_path` 已改成本地路径） |
| Whisper | **用本地 `checkpoints/whisper/large-v3.pt`**（见 §3 的 ASR shim，省 3 GB HF 权重） |

## 3. ASR shim（关键）

仓库原版 `WhisperASR` 用 `AutoModelForSpeechSeq2Seq.from_pretrained('openai/whisper-large-v3')`，需要 3 GB 的 HF 权重。
`tools/a090_asr_shim.py` 提供同 API 的 `OpenAIWhisperASR`，直接加载 openai 格式的 `large-v3.pt`：

```python
import tools.a090_asr_shim as shim
shim.install()   # 替换 recognition.whisper.WhisperASR 与 speech_recognition.WhisperASR
```

特性：
- 延迟加载，并在每次 `recognize_speech_of_dataset` 结束后释放（15 GB 内存下的 OOM 防护；`A090_KEEP_ASR=1` 可关闭）
- 相对路径（配置里的 `../models/...`）会在 repo 根 / 父目录 / 默认路径中依次解析

## 4. 目录约定（容易踩坑）

config 里 `root_dir: ..`，即 **repo 的父目录**：

```
/opt/e2e/third_party/
├── speaker-anonymization/     # repo
├── data/vpc_data/             # 数据（kaldi 格式）
├── models/                    # 权重（Toucan/Vocoder/GAN/ECAPA/whisper-large-v3）
└── results/vpc/               # 输出
```

已建软链：`/opt/e2e/third_party/{data,models}` → repo 内对应目录。

## 5. 已跑通的验证

| 验证 | 结果 |
|---|---|
| Toucan 合成 | ✅ 3.94 s 语音（`results/a090/smoke_anon.wav`） |
| GAN 嵌入 | ✅ `(3, 192)` |
| ASR shim | ✅ 转写正常，`patched: True` |
| 匿名化 pipeline（单数据集合） | ✅ ASR → ECAPA → GAN → Toucan → `results/vpc/anon_speech/ims_sttts/libri_dev_enrolls/*.wav` |
| 评测冒烟（asv_orig + whisper） | ✅ 2 条匿名音：`sim(orig,anon)` 0.117 / 0.025（均值 **0.071**），`WER` 0.375 / 0.176（均值 **0.276**） |

## 6. 已知问题

| 问题 | 说明 |
|---|---|
| **多数据集连续跑 OOM** | whisper-large-v3 + Toucan 同时常驻 ≈ 12.5 GB → 被内核杀。**解法已实现**：`a090_precompute_asr.py`（只跑 whisper）+ `A090_SKIP_ASR=1` 跑 pipeline（只跑 Toucan） |
| **run_evaluation 的 EER=nan** | 评测流程已跑通（产出 `exp/vpc/asv_anon/cosine_out/*/scores`），但 toy 数据的 trials 只有 target 对，EER 无定义；需要真实 VPC trials |
| 最小 VPC 目录不含 `trials` | 已在 `build_a090_mini_vpc.py` 补 `enrolls`/`trials`/`utt2dur` |
| VCTK `common/diverse` | 只对 `vctk_dev_trials_f_all` 生成成功（其余 `_all` 未产出，因为 pipeline 在 VCTK 分支中断） |
| SEAME / MIAMI | **需授权**（LDC2015S04 付费、Bangor MIAMI 需注册）→ Table 3 当前不可复现 |
| VCTK | 约 11 GB 压缩 + 11 GB 解压，磁盘不足暂缓 |
| B2 / SSL 基线 | 需另找 VPC 官方代码/权重（未开始） |

## 7. 命令清单

```bash
# 环境自检（Toucan 合成）
/opt/e2e-a090-venv/bin/python tools/a090_env_check.py

# 模型自检（GAN；whisper 若已就位也会测）
/opt/e2e-a090-venv/bin/python tools/a090_models_check.py

# 构造最小 kaldi 数据（2 说话人 × 2 条）
/opt/e2e-a090-venv/bin/python tools/build_a090_mini_vpc.py

# 跑匿名化（单数据集合，避免 OOM）
cd /opt/e2e-repro && /opt/e2e-a090-venv/bin/python tools/run_a090_anon.py \
    --config anon/anon_ims_sttts_mini.yaml --gpu_ids 0

# 评测冒烟（asv_orig 相似度 + Whisper WER）
/opt/e2e-a090-venv/bin/python tools/a090_eval.py
```

## 8. 复现范围结论

- **可复现**：VPC 协议下的 Table 2（LibriSpeech + VCTK）——前提是补齐 VCTK 与 VPC trials；
- **不可复现（当前条件）**：Table 3（SEAME/MIAMI，授权数据缺失）；
- **代理指标**：MOS 类主观指标未做；隐私/效用用 EER + MER（与论文一致）。
