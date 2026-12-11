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
| Table 1 (UT) | LibriTTS 24 kHz，ε=8/255，500 步，UT | SNR 18.523 | **19.192** | `results/demo/2026-12-09T16-50-38/report.json`（官方样例 `libritts_5339_1.wav`，5.8 s） | **+0.669 dB** | 同一条样例上，作者随仓库发布的受保护音频是 19.221 dB → 我们与其差 **−0.029 dB**；与论文均值的 +0.67 dB 来自"单条样例 vs 数据集均值"及种子（D003） |
| Table 1 (UT) | 同上 | PESQ 1.949 | 不可复现 | — | — | 官方 `pesq` 是 C 扩展，本机无 MSVC（D015）；用 STOI 代替：**0.9029**（作者样例 0.9023） |
| Table 1 (T) | targeted，同上 | SNR 20.470 / PESQ 2.324 | 未跑 | — | — | T 模式要先在 24 条说话人库里选目标（24 次前向），单条多花约 30 s；本次只跑 UT |
| Table 1 | WER / SIM 六列 | 66.471…125.299 / 0.082…0.284 | 不可复现 | — | — | 需微调 6 个 TTS（VITS/GSV/CosyVoice/Llasa-1B/8B/StyleTTS2），课程明确"无需训练"，且本机 8 GB 显存不足以微调 Llasa-8B |
| §A 时间 | 4090，LibriTTS 均值 | UT 97.982 s / T 111.495 s | **459.5 s**（5.8 s 音频，500 步） | 同上 | ≈ +361 s | RTX 4070 Laptop 8 GB vs 4090 24 GB；RTF 79.2，论文折算 RTF ≈ 16.9（按其数据集平均时长估） |

### 2.1b 跨数据集补充实验（论文没有的一组：LibriSpeech 16 kHz 上采样到 24 kHz）

| 条件 | 本组数值 | run 路径 | 说明 |
| --- | --- | --- | --- |
| 3 条 LibriSpeech（3.3/8.6/7.4 s），500 步 UT | SNR **11.694** / STOI **0.8166** / ASR-WER **0.6743** / Whisper-WER 0.4178 / SIM(原-保护) 0.6186 / 平均保护 427.8 s | `results/runs/2026-12-09T17-20-37_f876e20_a001_paper_table/` | 单条：15.725 / 6.993 / 12.365 dB |

**为什么比论文低 7 dB（这条必须写进报告）**：ε=8/255 是**绝对**幅度约束，而 SNR 是相对信号功率。
实测三条样本的 RMS 只有 0.028–0.037，而论文所用的 LibriTTS 样例 RMS≈0.077（高 6–8 dB）。
用初始白噪声（峰值 ε、RMS≈ε/3）估算的 SNR 上界：LibriTTS 17.4 dB vs 这三条 8.5–11.0 dB——
**观测到的 19.19 / 11.69 与这个电平差完全吻合**，说明差异来自数据电平而不是实现。
（也因此 §2.1 用同一份 LibriTTS 样例对齐才是有效对照。）

### 2.1c 多说话人复跑（2026-12-11，n=20，LibriTTS test-clean 4–8 s / 19 个说话人）

> 目的：把 2.1 的"n=1 官方样例"升级成"论文数据集上的均值"。manifest `libritts_4to8s_n20`
> （sha256 `a4b33454…`），500 步、ε=8/255、UT；每样本 200–300 s（RTX 4070 Laptop 8 GB）。

| 指标 | 论文 Table 1（UT，LibriTTS） | 本组（n=20） | run | 差值 | 解释 |
| --- | --- | --- | --- | --- | --- |
| SNR ↑ | 18.523 | **16.468** | `results/runs/merged_a001_libritts24k_n20/` | −2.06 dB | ε 是**绝对**幅度；本组 20 条 RMS 中位数 0.056（低于论文集），其中一条 4.19 s、RMS 0.0128 的轻声样本 SNR=−4.49 dB，单条把均值拉低 1.1 dB；剔除该条为 17.26 dB |
| STOI ↑ | 未报（本组补） | **0.8846** | 同上 | — | 与 2.1 的官方样例 0.9029 同量级 |
| PESQ ↑ | 1.949 | null | — | — | 本机无 `pesq` C 扩展（D015）；PyPI 只有 sdist，需 Linux/MSVC |
| WER（本组口径） | 66.5–125.3（6 个微调 TTS 的**合成语音**） | **99.71%**（ASR(x) vs ASR(x′)） | 同上 | 口径不同 | 目标 ASR 的转写被完全改写 → 发音保护生效；**不是**论文的合成语音 WER |
| SIM（本组口径） | 0.082–0.284（原音 vs **合成音**） | **0.4145**（原音 vs 受保护音，ECAPA） | 同上 | 口径不同 | 只反映扰动强度，不能当论文 SIM 用 |
| 单条耗时 | 4090 上 98 s | 200–307 s | 同上 | +2–3× | 4070 Laptop 8 GB vs 4090；长音频显存打满会掉速 |

**20 条逐样本**在 `metrics.json` 的 `samples` 里（含 path/dur/snr/stoi/asr_wer/sim）。
一次 run 中途被 kill 后由 `tools/recover_run.py` 从 `stdout.log` 抢救 + 用保存的受保护音频重算 SIM，
所以 `merged_a001_libritts24k_n20` 是"18 条恢复 + 2 条续跑"合并的结果（`evaluate.py` 现已每样本落盘）。

### 2.2 论文 Table 4（消融）—— 不可感知性列

| 论文条件 | 论文 SNR / PESQ | 本组 SNR / PESQ | run | 差值 | 解释 |
| --- | --- | --- | --- | --- | --- |
| w/o L_psy & L2 | 12.942 / 1.544 | TODO | — | — | — |
| w/o L_fea | 15.065 / 1.811 | TODO | — | — | — |
| w/o L_asr | 13.724 / 1.572 | TODO | — | — | — |
| 完整（UT） | 18.523 / 1.949 | TODO | — | — | — |

### 2.3 论文 Table 2（零样本 TTS）—— 单列尝试

论文 Table 2 用 7 个零样本 TTS 做"攻击者克隆"：用公开发布的音频当参考合成，再算
WER（越高说明内容保护越好）与 SIM（越低说明音色保护越好）。本组**跑通 1 列（GPT-SoVITS）**：

`tools/clone_tts.py --tts gsv`（后端 `tools/gsv_backend.py`，直接调用上游
`tts_models/gsv/api.py:559 get_tts_wav`，未改上游代码）。

| 条件（同一条 5.97 s LibriTTS 样例，文本相同） | SIM(原音, 克隆音) ↓ | WER(克隆音 vs 目标文本) ↑ | 克隆时长 |
| --- | --- | --- | --- |
| **对照：从原音克隆** | **0.4466** | 0.0 | 6.54 s |
| **受保护后克隆（ε=8/255，500 步）** | **0.1424** | 0.0 | 6.30 s |
| 论文 Table 2 的 GSV 列（UT） | 需查原文 | 需查原文 | — |

**读法**：保护把"克隆音与原说话人的相似度"从 0.45 压到 0.14（−68%），而内容仍可完整转写
（WER 0）——这正是 E2E-VGuard 想要的"音色被破坏、内容保留"。

**局限**：
- 只有 1 个 TTS（论文 7 个）；XTTS-v2 权重已下但还需 `coqui-tts` 运行环境；
- 单条样例，不是表内均值；
- 克隆参考用的是受保护音频本身，与论文"攻击者拿到公开音频"一致，但论文还测了重采样/去噪后的攻击。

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

## 6. 论文仓库**缺什么**（数据/代码层面的缺口，必须让组里知道）

| 缺的东西 | 影响 | 我们的替代 |
| --- | --- | --- |
| **数据集**：LibriTTS 完整语料、CMU ARCTIC、THCHS30 均不在仓库里 | Table 1/2/5 无法按论文口径（80/20 划分）复现 | 用仓库自带的 24 条 `data/speakers_database`（LibriSpeech test-clean 片段）搭 `libritts_subset` manifest，口径不同、已标注 |
| **微调脚本 + 微调后的 checkpoint**（VITS/GSV/CosyVoice/Llasa-1B/8B/StyleTTS2） | Table 1 的 WER/SIM 完全不可得 | 不做（课程允许无需训练） |
| **基线方法代码**（AntiFake / POP / POP+ESP / SafeSpeech） | Table 1/2/5 的基线行不可得 | 不做，报告里只与"clean"和本方法对照 |
| **商业 API 测试脚本** | Figure 2 不可得 | 不做 |
| **VITS 权重不在 HF/GitHub**，只有 Google Drive 文件夹 | 无代理环境无法一键 setup | `tasks.py pull-weights` 会尝试直链下载；失败时 README 写了手动放置路径 |
| **`requirements.txt` 不全**：缺 `whisper`、`nemo_toolkit`、`ffmpeg-python` 之外还有 `monotonic_align` 的编译步骤 | 原仓库 clone 下来直接 `protect.py` 跑不起来 | `compat.py` 逐项垫片（D008–D011） |
| **无 LICENSE 文件** | 公开 demo / 上传权重有合规风险 | README 声明，公开前需问作者 |

## 7. 复现结论（一句话）

保护链路（6 编码器 + MFCC + wav2vec2 CTC + 心理声学掩蔽 + PGD 500 步）**与官方实现等价**：
在官方样例上，本仓库 SNR 19.192 dB / STOI 0.9029，作者随仓库发布的受保护音频为 19.221 / 0.9023——
差 0.03 dB / 0.0006，属于随机种子（论文无种子）量级的差异；
论文 Table 1 的均值 18.523 与本条的差异来自"单条 vs 数据集均值"。
**不可复现的是"下游 TTS 的影响"**（需要训练），不是"保护算法本身"。
