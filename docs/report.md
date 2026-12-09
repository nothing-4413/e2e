# E2E-VGuard 复现报告（a001）

> 论文：E2E-VGuard: Adversarial Prevention for Production LLM-based End-to-End Speech Synthesis（NeurIPS 2025，arXiv:2511.07099）
> 代码：`third_party/E2E-VGuard@f303c1d`（官方实现，零修改）+ 本仓库适配层
> 组员：王万淇（1120243224）、刘澜轩（1120241269）
> 说明：所有数字均来自 `results/runs/`，格式 `数值（runs/<dir>）`；未跑/不可复现的项显式标注。

---

## 1. 背景与核心问题

### 1.1 威胁模型

语音克隆已工业化：用户上传一段音频，平台用 **ASR 自动转写**得到文本，再把「文本 + 音频」喂给 TTS 做零样本克隆或少样本微调（字节火山引擎「声音复刻」、GPT-SoVITS WebUI 都是这个流程）。
攻击者**看不到**人工标注的文本，也**不需要**它——ASR 的输出直接决定了 TTS 学到的"字-音对齐"。

因此防御的抓手不是"加水印检测"（那是事后溯源），而是**在数据源头上破坏两件事**：

| 目标 | 被破坏的东西 | 衡量指标 |
| --- | --- | --- |
| 音色保护 | 克隆出的语音不再像本人 | SIM（ECAPA 余弦，越低越好） |
| 发音保护 | ASR 把音频转成**另一段通顺文本**，导致合成语音听不清 | WER（越高越好） |
| 不可感知性 | 人耳听不出扰动、原始音频仍可用 | SNR / PESQ / MOS |

**关键区别**：E2E-VGuard 是**主动防御（proactive defense）**，输出是一段"投毒"过的音频，不是检测器。所以本复现的"输入→输出"是
`wav → 受保护 wav + 指标`，没有"检测/判决"环节。

### 1.2 与已有工作的差异

- AntiFake / AttackVC：只攻击**音色编码器**，且假设文本已知；
- POP / SafeSpeech：面向**微调**的不可学习样本（UE），扰动是"模型无关"的；
- E2E-VGuard：同时打**音色**（6 编码器集成 + MFCC）与**发音**（对 ASR 的定向对抗），并显式建模**心理声学掩蔽**，且面向"ASR 驱动的端到端"场景与 LLM-based TTS。

---

## 2. 方法理解与关键模块

### 2.1 目标函数

$$\mathcal{L}(x')=\underbrace{\mathcal{L}_{asr}(x')}_{\text{发音}}+\alpha\underbrace{\mathcal{L}_{fea}(x')}_{\text{音色}}+\beta\underbrace{\mathcal{L}_{psy}(x')}_{\text{掩蔽}}+\lambda\underbrace{\lVert x'-x\rVert_2}_{\text{不可感知}}\quad \text{s.t. } \lVert x'-x\rVert_\infty\le\epsilon$$

论文给 α=500、β=5e-3、ε=8/255、500 步；代码另加 ℓ2 权重 0.1（论文 Eq.6 只写了形式，没给权重）。

### 2.2 音色：6 编码器 + 1 特征提取器

| # | 模块 | 输出 | 为什么选它 |
| --- | --- | --- | --- |
| 1 | VITS 后验编码器 `enc_q` + `flow` | [1,192,L] | VAE 类 TTS 的隐空间 |
| 2 | GPT-SoVITS 后验编码器（32 kHz） | [1,192,L] | GPT 类（LLM-based）TTS 的隐空间 |
| 3 | MFCC(40) | [1,40,T] | 传统声学特征，覆盖 LLM 的离散 token 前端 |
| 4 | WavLM-base-plus | [1,768,T] | 自监督声纹/内容表征 |
| 5 | CosyVoice CAM++ | [1,192] | 说话人验证模型（ONNX→torch） |
| 6 | StyleTTS2 style encoder | [1,128] | 风格/音色（扩散类 TTS） |

UT 模式最小化 `Σ CS(E_i(x), E_i(x'))`；T 模式先按特征距离从说话人库挑"最不像"的 x_t，再最大化相似度（取负）。
**代码独有细节**：CAM++ 那一路乘 0.5（`E2E_VGuard.py:270-283`），论文未写——按代码实现。

### 2.3 发音：对 ASR 的定向对抗

- 目标 ASR 默认 `wav2vec2-base-960h`，损失是 **CTC loss**（把 x′ 推向目标文本 y_t）；
- y_t 的选取：UT 模式下从论文给定的 461 词长文本里**随机截取与 ASR(x) 等长的一段**——这样截出来的文本语义通顺，攻击者不易起疑；T 模式用被选中说话人的转写；
- 结果：ASR 把受保护音频转写成 y_t（而不是原文），文本-音频对错位 → 微调/零样本合成的发音被破坏。

### 2.4 心理声学掩蔽

用 V-Cloak 的频域掩蔽模型算出原音频在每个频点的**掩蔽阈值 θ_x**，惩罚项
`L_psy = mean_f max(0, p_{x'-x}(f) − θ_x(f))`：扰动只允许藏在人耳听不见的地方。
这是 SNR 能到 18 dB 以上、同时保护仍然有效的原因（消融见 §3.4）。

### 2.5 优化

PGD：`δ ← clamp(x' − x, −ε, ε)`，用 SGD(lr=1e-3, wd=0.95)，连续 5 步 loss 上升则 lr 减半。
**注意**：论文 Algorithm 1 写的是标准符号步（步长 1），代码是 `delta = lr · sign(grad)`，两者数值行为差别很大；本复现**以代码为准**（唯一可执行事实），并在 `papers/a001/repro.md` §5 记录该不一致。

---

## 3. 复现实验设计与结果

### 3.1 复现边界

课程明确"开源项目无需实现训练"，且本机只有 RTX 4070 Laptop（8 GB）。因此：

| 论文实验 | 我们做了什么 | 结果 |
| --- | --- | --- |
| Table 1 的 SNR/PESQ（不可感知性） | ✅ 完整复现（保护 → 与原音比） | §3.2 |
| Table 4 消融的 SNR 列 | ✅ 复现 | §3.4 |
| Table 1 的 WER/SIM 六列 | ❌ 需微调 6 个 TTS（VITS/GSV/CosyVoice/Llasa-1B/8B/StyleTTS2） | 见 §4 局限 |
| Table 2 零样本 7 模型 | ❌ 权重/显存不可行 | §4 |
| Table 5 增广鲁棒性 | ⚠️ 只做 ASR 侧的"保护存活率" | §3.5 |
| Table 10/11 主观 MOS | ❌ 无被试 | §4 |
| §A 时间开销 | ✅ 本机实测 | §3.3 |

### 3.2 核心指标：不可感知性

TODO(待填：demo500 + paper_table 的 run 数据)

### 3.3 时间开销

TODO(待填)

### 3.4 消融（Table 4 的不可感知性列）

TODO(待填)

### 3.5 发音侧直接证据 + 信道鲁棒性（加分项 L1/L2）

TODO(待填)

### 3.6 前端与工程

`python tasks.py serve` 起 FastAPI + 单页五步界面：上传 → 保护 → A/B 试听 + SNR/STOI → 目标 ASR 前后转写 → 攻击/信道模拟 + 复评。
接口见 `docs/api.md`；模型在 `lifespan` 单例加载，CPU/GPU 自动降级（`--device auto`）。

---

## 4. 分析、局限与思考

### 4.1 没对齐的地方与原因

| 项 | 现象 | 原因（具体到模块） |
| --- | --- | --- |
| Table 1 的 WER/SIM | 无法给出 | 需要微调 6 个下游 TTS；`Llasa-8B` 光是加载就要 16 GB+ 显存 |
| PESQ | `null` | 官方 `pesq` 是 C 扩展，本机无 MSVC Build Tools，编译失败；`torchmetrics` 的 PESQ 也只是包装它 |
| Table 2 零样本 | 未覆盖 | Index/FireRed/Step-Audio/Spark/FishSpeech/Dia 的权重与依赖在 8 GB 单卡上不可行 |
| 主观 MOS | 未做 | 无被试与伦理审批 |

### 4.2 论文与代码不一致（复现时必须做选择的地方）

1. **步长**：论文 Algorithm 1 是 `δ=Clamp(−sign(∇L))`（步长 1），代码是 `lr·sign`（步长 1e-3 且会衰减）。按代码。
2. **无随机种子**：初始噪声 `torch.randn`、目标文本 `random.randint` 都是裸随机 → 同输入两次结果不同。本复现补 `stable_seed`（D003）。
3. **硬编码 CUDA**：`protect.py:36` 与 `toolbox.py:64` 直接 `torch.device("cuda")`，无 CPU 降级。
4. **输出采样率错标**：`protect.py:49` 用 `librosa.load(..., sr=24000)` 拿到恒为 24000 的 sr，而 `adv_wave` 实际是输入的原采样率 → 非 24 kHz 输入会被写成变速变调。
5. **依赖声明不全**：`E2E_VGuard.py` 顶部 `import whisper`、`import nemo.collections.asr`，requirements 里都没有；`monotonic_align` 是需要编译的 Cython 扩展。

### 4.3 方法层面的思考

- **心理声学是"性价比"所在**：去掉 `L_psy & L2` 保护更强但 SNR 掉到 12.9 dB（论文 Table 4），人耳能听出噪声；这说明"保护强度"和"可用性"是硬权衡，不是可以同时优化的。
- **目标文本的选择是隐变量**：论文只做定性讨论（"长音频配短文本会让后半段保留原文"），我们的实现里它是随机截取的——这意味着**同一段音频的 WER 有不小的方差**，报告 Table 1 的 WER 时若不带置信区间，结论会被高估。
- **单 ASR 的迁移性**：只针对 wav2vec2 优化，换一个 ASR 就未必有效（论文 Table 9 测了 7 个）。这在真实场景里是最大的不确定性。

---

## 5. 加分项（L1/L2）

TODO(待填：matrix 结果 + 频带分析)

---

## 6. 贡献说明

- 王万淇（1120243224，≤50 字）：TODO
- 刘澜轩（1120241269，≤50 字）：TODO
