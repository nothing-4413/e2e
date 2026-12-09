# 复现记录：a001 / E2E-VGuard

> 论文：arXiv:2511.07099v1（NeurIPS 2025）｜ 代码：`third_party/E2E-VGuard@f303c1d`
> 规则（agent.md §3.4）：本表只写**有 run 支撑**的数字，格式 `数值（runs/<dir>）`；
> 未跑出来的写 `TODO(未跑)`，跑不了的写 `不可复现 + 具体原因`，禁止"差不多/基本一致"。

## 1. 复现范围（一句话）

**只做推理链路**：保护算法逐行对齐官方实现（6 编码器 + MFCC + wav2vec2 CTC + 心理声学掩蔽 + PGD 500 步），
评测落在**不依赖下游 TTS 微调**的列（SNR / PESQ / STOI / 时延）+ 发音侧的直接证据（ASR 转写前后）；
下游合成用本地可跑的零样本模型单列对照，其余 15 个合成器与 3 个商业 API 明确不覆盖。

## 2. 论文表 vs 本组表

### 2.1 论文 Table 1（LibriTTS，微调 6 个 TTS）—— 只对齐不可感知性列

| 论文表/图 | 论文条件 | 论文数值 | 本组数值 | run 路径 | 差值 | 解释 |
| --- | --- | --- | --- | --- | --- | --- |
| Table 1 (UT) | LibriTTS，ε=8/255，500 步，UT | SNR 18.523 | TODO(未跑) | — | — | — |
| Table 1 (UT) | 同上 | PESQ 1.949 | TODO(未跑) | — | — | — |
| Table 1 (T) | targeted，同上 | SNR 20.470 | TODO(未跑) | — | — | — |
| Table 1 (T) | 同上 | PESQ 2.324 | TODO(未跑) | — | — | — |
| Table 1 | WER / SIM 六列 | 66.471…125.299 / 0.082…0.284 | 不可复现 | — | — | 需微调 6 个 TTS（VITS/GSV/CosyVoice/Llasa-1B/8B/StyleTTS2），课程明确"无需训练"，且本机 8 GB 显存不足以微调 Llasa-8B |
| §A 时间 | 4090，LibriTTS 均值 | UT 97.982 s / T 111.495 s | TODO(未跑) | — | — | 本机 RTX 4070 Laptop 8 GB，预期更慢 |

### 2.2 论文 Table 4（消融）—— 不可感知性列

| 论文条件 | 论文 SNR / PESQ | 本组 SNR / PESQ | run | 差值 | 解释 |
| --- | --- | --- | --- | --- | --- |
| w/o L_psy & L2 | 12.942 / 1.544 | TODO | — | — | — |
| w/o L_fea | 15.065 / 1.811 | TODO | — | — | — |
| w/o L_asr | 13.724 / 1.572 | TODO | — | — | — |
| 完整（UT） | 18.523 / 1.949 | TODO | — | — | — |

### 2.3 论文 Table 2（零样本 TTS）—— 单列尝试

| 模型 | 论文 WER / SIM（UT） | 本组 WER / SIM | run | 差值 | 解释 |
| --- | --- | --- | --- | --- | --- |
| XTTS-v2 | 5.761 / 0.173 | TODO | — | — | 若本地起不来则记"不可复现（依赖/显存）" |

### 2.4 论文没有、本组新增的口径（写报告时要单独说明）

| 指标 | 定义 | 用途 |
| --- | --- | --- |
| `asr_wer` | WER(ASR(x), ASR(x′))，目标 ASR = wav2vec2-base-960h | 发音保护**机制**是否生效（论文 Table 1 的 WER 是"合成语音"的 WER，口径不同） |
| `asr_wer_vs_target` | WER(y_t, ASR(x′)) | 定向攻击是否真的把 ASR 推向目标文本 |
| `keep_rate` | 攻击后 `asr_wer > 0.5` 的样本比例 | 加分项 L2 的"保护存活率" |
| `sim_orig_vs_protected` | ECAPA 余弦（原音 vs 受保护音） | 只反映扰动强度，**不是**论文的 SIM（论文 SIM = 原音 vs 合成音） |

## 3. 决策记录（论文没规定、我们必须拍的值）

| id | 日期 | 人 | 参数 | 取值 | 依据 | 影响 |
| --- | --- | --- | --- | --- | --- | --- |
| D001 | 2026-12-09 | LLX | 设备选择 | `--device auto`（有 CUDA 用 cuda，否则 cpu） | 课程要求无 GPU 自动降级（agent.md §9.5）；上游硬编码 cuda | CPU 可跑但慢 10× 以上 |
| D002 | 2026-12-09 | LLX | 运行环境 | Windows 11 + Python 3.10.11（嵌入式）+ torch 2.3.0+cu121 | 本机只有 Windows；上游环境为 Ubuntu 20.04 + conda py3.10 | 数值应等价，CUDA kernel 版本差异可能带来 ~1e-6 级差异 |
| D003 | 2026-12-09 | LLX | 随机种子 | `stable_seed("a001", 20251209, tag, len)` 播种 random/numpy/torch | 上游无种子；不固定则同输入两次结果不可比（agent.md §5.3） | 与论文数字的差异包含种子影响，属**主动偏离** |
| D004 | 2026-12-09 | LLX | 目标文本 | `random_slice`：从上游 `long_script` 随机截取与 ASR(x) 等长的一段，并**显式记录**到 metrics.json | 与 `E2E_VGuard.py:438-445` 完全相同的分布，只是把隐含随机显式化 | 可追溯；不再"猜"本次用的目标文本 |
| D005 | 2026-12-09 | LLX | 指标口径 | SNR 波形域；PESQ **wideband @16 kHz**；STOI @16 kHz；WER 词级（标点/大小写归一） | 论文只写"PESQ 范围 −0.5~4.5"（即 WB），采样率未写明 | 若论文实际用 NB，PESQ 会系统性偏低 |
| D006 | 2026-12-09 | LLX | 长音频处理 | 默认**不切片**（`chunk=-1`）；UI/长音频可设 8–12 s 切片 | 8 GB 显存放不下 98 s 的反传图 | 切片破坏全局掩蔽阈值与 ASR 上下文，SNR/WER 会与整段不同 |
| D007 | 2026-12-09 | LLX | 评测 Whisper | `base`（论文用 `medium`） | 显存与下载稳定性；small(461 MB) 经代理多次截断，base(139 MB) 校验通过 | WER 绝对值会有系统性差异，报告中说明 |
| D008 | 2026-12-09 | LLX | NeMo 目标 ASR | 不支持（Conformer/CitriNet 抛 ImportError） | `nemo_toolkit` 体积大、与 torch2.3 冲突；论文 Table 9 的这两个模型不复现 | 只影响 Table 9 |
| D009 | 2026-12-09 | LLX | GSV 权重加载 | 自实现 `load_gsv_sovits`：`torch.load` → `SynthesizerTrn`（vendored 类）→ `load_state_dict(strict=False)` | 上游 `change_sovits_weights` 顶部级联 gradio/funasr/pyopenjtalk 等与 enc_q 无关的依赖 | 权重与网络类完全相同，只去掉 UI 与 `weight.json` 落盘 |
| D010 | 2026-12-09 | LLX | StyleTTS2 构建 | 复制 `toolbox.build_models_styletts2`，加 `device` 参数 + 用空壳替换 espeak 文本前端 | 该函数硬编码 `cuda` 且强制构造 espeak 后端（Windows 无 espeak-ng） | 风格编码器权重与结构一致；文本前端不参与本方法 |
| D011 | 2026-12-09 | LLX | `torch.load` | 统一 `weights_only=False` | torch≥2.6 默认 True，会拒绝含 config 的 ckpt | 仅加载行为，不影响数值 |
| D012 | 2026-12-09 | LLX | 评测输入采样率 | 一律重采样到 **24 kHz** 再保护 | `protect.py` 的 `TARGET_SR=24000` 口径 | 16 k 源音频被上采样，8–12 kHz 频段无真实内容，掩蔽阈值极低，扰动集中在低频 |
| D013 | 2026-12-09 | LLX | 信道矩阵指标 | `wer_vs_orig`、`wer_vs_target`、`keep_rate`、攻击后 SNR | 论文 Table 5 的 WER/SIM 依赖微调，本组改用 ASR 侧直接证据 | 属自定义口径，不能与论文表直接比 |
| D014 | 2026-12-09 | LLX | 权重来源 | HF 公开仓库 + Google Drive（VITS）；sha256 记入 `weights/manifest.json` | 上游 `download_models.py` 的同一批仓库 | 若 HF 仓库改动，sha256 校验会失败并提示 |
| D015 | 2026-12-09 | LLX | PESQ 实现 | **本机无法计算 PESQ**：官方 `pesq` 包是 C 扩展，需要 MSVC Build Tools，本机没有 → `pesq=null` | 试过 `pesq==0.0.4`（编译失败）、`torchmetrics` 的 PESQ（只是包装 `pesq`）、`torch-pesq`（是**可微近似**，量纲与 1.9~4.5 的 PESQ 不同，不能混用） | Table 1 的不可感知性列只能用 SNR + STOI 对齐；报告中显式声明 |
| D016 | 2026-12-09 | LLX | speechbrain 加载 | Windows 下把 `pathlib.Path.symlink_to` 临时替换成 copy | speechbrain 1.0 的 `fetch()` 用 symlink 建 HF 缓存链接，非管理员报 WinError 1314 | 只影响缓存布置，不影响 ECAPA 权重与数值 |
| D017 | 2026-12-09 | LLX | ffmpeg | 用 `imageio-ffmpeg` 自带二进制，复制成 `tools/bin/ffmpeg.exe` 并加进 PATH | 本机未装 ffmpeg；whisper 只认命令名 `ffmpeg` | MP3/AAC/Opus 攻击与 whisper 读取都依赖它 |
| D018 | 2026-12-09 | LLX | Whisper 版本 | `base`（论文 `medium`） | 本机下载 `small`（461 MB）多次被代理截断；`base`（139 MB）一次校验通过 | WER 绝对值系统性偏高，只用于"转写是否被改坏"的定性对照 |

## 4. 与上游代码的差异清单（`tools/diff_upstream.py` 可复现）

| 文件 | 差异 | 理由 |
| --- | --- | --- |
| `src/plugins/a001/compat.py` | 新增 | 见 D008/D009/D010/D011 |
| `src/plugins/a001/adapter.py` | 新增 | 统一接口 + 种子 + 落盘 |
| 上游 `E2E_VGuard.py` / `masker.py` | **零修改** | 保证"论文核心方法正确复现" |

## 5. 未复现清单（写报告"局限"）

1. Table 1 的 WER/SIM 六列（需微调 6 个 TTS）；
2. Table 2 除 XTTS 外的 6 个零样本模型（权重体积 / 依赖 / 显存）；
3. Table 3 的 ICL 模型（F5/E2/VALLE-X）；
4. Table 5 的完整 13 种增广 × 2 模型 × WER/SIM（只做 ASR 侧存活率）；
5. Table 9 中 Conformer/CitriNet/Whisper 作为**目标** ASR（只做 wav2vec2）；
6. Table 10/11 主观 MOS（无被试）；
7. Figure 3 真实重放实验（无设备）；
8. 商业 API（无账号）。
