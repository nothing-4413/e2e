# 代码侧审计与补齐记录（2026-12-11）

> 触发问题：*"补齐代码侧，检查是否存在问题，例如是否符合论文的要求，理论上是否能实现实验目标。"*
> 审计范围：`src/`、`tools/`、`app/`、`tasks.py`、`Makefile`、`tests/`、上游 `third_party/`、`results/` 已有 run。
> 规则：证据带 `文件:行`；**本轮没有重跑的长实验都标了"未复验"**；数字只引已有 `metrics.json`。

---

## 0. 一句话结论

**方法链路是"对的"，但"可验证的复现"只完成了不到一半，且搬家后 a001 实际是坏的（已修）。**

- a001：保护算法与官方 `third_party/E2E-VGuard@f303c1d` **零修改、逐行等价**；但评测集用错（16 kHz LibriSpeech 当 LibriTTS）、VITS 支路 16 层随机初始化且播种太晚、`initialize()` 不重置、Table 1 的 WER/SIM 六列需要训练 → 不可得。
- a009：算法与上游等价、超参对齐论文；但**尾部 `(T mod 120)` 帧完全没被扰动**（5.6 s 漏 1.8 s）、数据是 24 个不同说话人（论文是单说话人 70/30）、SPR/DPR 从未真正计算、RTC 计时缺同步 → Table 2/4 不可达。
- a090：**没有 adapter、没有权重、子模块是空目录**，前端也没有入口 → 三篇缺一篇，这是当前最大的完成度风险。
- 工程侧：`make parity` 会"空转通过"或直接 exit 2；`make setup` 在干净机器上必失败（`.py310` 被 gitignore、硬编码 7890 代理、锁文件带本机绝对路径）。

**"理论上能否实现实验目标"**：能，但要接受三个硬边界——① 需要训练才能得到的列（a001 Table 1 的 WER/SIM 六列、a009 的半知情 ASV）**不做**；② 授权数据（SEAME/MIAMI）**拿不到**；③ a001 单条 500 步 ≈ 430 s，样本量只能到 20–30 条量级。在这三条边界内，**Table 1/4 的不可感知性列、a009 Figure 3a + Table 4 的趋势、以及三篇的"野生音频保护"演示都能做出来**；论文的"有效性"主结论（a001 WER/SIM、a009 SPR/DPR）只能给代理证据。

---

## 1. 本轮已修（可直接验收）

| # | 问题 | 位置 | 修法 | 验证 |
|---|---|---|---|---|
| 1 | **搬家后 a001 直接崩**：`third_party/E2E-VGuard/checkpoints` junction 丢失，上游 `checkpoints/VITS/pretrained_ljs.pth` FileNotFoundError | `tasks.py:103-123` | 重跑 `python tasks.py link` | `tools/evaluate.py --limit 1 --epochs 2` 已跑通 |
| 2 | VITS 16 层 speaker-conditioning 随机初始化，且 `seed_everything` 在 `load()` **之后** → 同一音频两次嵌入余弦 0.14 | `src/plugins/a001/adapter.py:96-101` | 构造前 `torch.manual_seed(cfg.seed)` | 待 a001 新 run 复验 |
| 3 | 一个 defender 连跑 N 条，`lr`/`last_ls` 跨样本残留（官方是每条一个进程） | `adapter.py:148-149` | `protect()` 开头调 `initialize()` | 同上 |
| 4 | targeted 模式被 adapter 预生成 target_text 短路，拿不到目标说话人转写 | `adapter.py:162-163` | 仅 `timbre_mode != "targeted"` 时预生成 | `--timbre-mode targeted` 待跑 |
| 5 | Table 4 消融的随机种子带 variant 名 → 4 个变体初始 δ/目标文本都不同 | `tools/evaluate.py:150` | tag 改成 `abl_{i}` | 单测 |
| 6 | a009 尾部漏保护（5.6 s 漏 1.8 s 逐比特相同） | `src/plugins/a009/adapter.py`（`_add_noise_full`）、`config.py` `enkidu_full_coverage` | 余数帧按 `δ[:, :, :rem]` 补齐；置 False 可回退上游行为 | 实测 tail max\|Δ\| 0 → 0.081 |
| 7 | a009 RTC 不计 `cuda.synchronize()`、无 warmup → 首次 143 ms 被当成 RTC | `adapter.py` `apply()` / `warmup()` | 计时前后同步 + `warmup()` | 实测 5.6 s：143 ms（首次）→ 0.4 ms（热） |
| 8 | a009 UFP 只读 `.cache/a009`，文档却写 `checkpoints/a009` → 换机静默重训 | `adapter.py` `ufp_path()/ufp_shipped_path()` | 交付位优先、写入仍走 `.cache` | 单测/加载路径 |
| 9 | a009 `set_device` 不更新 ECAPA 单例 device | `adapter.py:set_device` | 同步 `embedder.device` | 代码审阅 |
| 10 | `/api/metrics` 在 24 kHz 上算 PESQ/STOI（P.862 只支持 8/16 k） | `app/backend/main.py:_metrics` | 统一重采样 16 k | 单测 |
| 11 | 死函数 `_adapter()` 引用不存在的 `STATE["adapter"]` | `main.py:63-67` | 删除 | 导入测试 |
| 12 | 同步重活跑在 `async def` 里，一个 a001 请求（7 min）钉死整个服务 | `main.py:protect/transcribe/metrics` | `run_in_threadpool` + `MODEL_LOCK` | 代码审阅 |
| 13 | `/health` 每次重算 1.3 GB 权重的 sha256（实测 1.54 s/次） | `main.py:_fingerprint` | 进程内缓存 | 代码审阅 |
| 14 | 上传无上限、无扩展名校验，坏文件 500 带栈 | `main.py:_save_upload` | 25 MB 上限 + 扩展名白名单 + 400 | 代码审阅 |
| 15 | 响应缺 `elapsed_ms`/`fingerprint`（§4.3 硬要求） | `main.py:protect` | 已补，并加 `metric_notes` 解释 PESQ 为空 | 代码审阅 |
| 16 | `make parity` 选到失败中断的 run → exit 2；或零指标 → "PARITY OK" | `tools/parity_check.py` | 只选有 `metrics.json` 且 exp 匹配的 run；零可比指标直接 FAIL | `pytest tests/test_regressions.py` |
| 17 | `freeze` 无条件覆盖基线、slug 写死 a001 | `tools/freeze_baseline.py` | 已存在即拒绝（`--out` 新版本 / `--force`）；slug 从 metrics 取 | 单测 |
| 18 | manifest 行内 `sha256` 从不校验（改音频照跑） | `tools/evaluate.py:_verify_manifest` | 评测前逐行比对，失败 exit 2 | 单测 |
| 19 | `_clean` 只挡 NaN，`inf` 写成非法 JSON `Infinity` | `tools/evaluate.py:_clean`、`main.py` | 非有限一律 null | 单测 |
| 20 | 矩阵的 SNR 对 speed/crop/opus 无意义（−2.6 dB / −3.3 dB 纯属时间错位） | `tools/evaluate.py:exp_matrix` | 长度不一致记 null；攻击后统一重采样；噪声种子走 `stable_seed` | 代码审阅 |
| 21 | PESQ "torchmetrics 兜底"是死路（它只 `import pesq`），且注释误导 | `src/core/metrics.py:pesq_score` | 删死分支，只提示一次 + 留 metric_notes | 实测 `nan` + 提示 |
| 22 | 纸面数据：`libritts_subset` 名不副实（其实是 LibriSpeech 16 k），LibriTTS 已下载却没用于评测 | `data/manifests/` | 新增 `tools/build_split.py` + `libritts_test_n100`（100 条 24 kHz）/ `librispeech_spk4446_n100`（单说话人 100 条 70/30） | manifest sha256 已生成 |
| 23 | a009 按 manifest 顺序硬切，跨说话人 | `tools/evaluate_a009.py:65` | 有 `split` 字段就按 train/test 取 | 已用新 manifest 跑出 run |

单测：`python -m pytest -q tests` → **16 passed**（新增 6 条回归测试）。

---

## 2. a001（E2E-VGuard）

### 2.1 与论文一致的部分（不用改）

- 上游 `E2E_VGuard.py`/`masker.py` **零修改**（`git status` 只有 `__pycache__/`、`checkpoints/`），目标函数 = 6 编码器特征 + MFCC + wav2vec2 CTC + V-Cloak 掩蔽 + L2，权重 500/1/5e-3/0.1 与代码一致。
- 官方样例（5.8 s，24 kHz）SNR **19.192 dB / STOI 0.9029**，作者发布的受保护音频 **19.221 / 0.9023** —— 这是链路等价的最硬证据（`results/demo/2026-12-09T16-50-38/`）。
- 16 kHz 源上采样到 24 kHz 再保护（D012）**是对的**：上游 `protect.py` 用 `librosa.load(sr=24000)` 取采样率却用原生 sr 优化，非 24k 输入会被写成变速变调。

### 2.2 偏差（已在 §1 修了一部分）

| 项 | 现象 | 结论 |
|---|---|---|
| VITS 16 层随机初始化 | `LibriTTS_VITS.json`（n_speakers=10）加载单说话人 `pretrained_ljs.pth`，`enc_q.enc.cond_layer.*` 等 20 层缺失 | 上游缺陷；本轮改成"构造前播种"，并把这条写进报告局限 |
| `initialize()` | 官方每条音频一个进程 = 每条重置 lr；本组连跑会继承上一条的学习率衰减 | 已修 |
| 优化器实际惰性 | `opt_noise.step()` 后 `adv_wave = delta + adv_wave` 重新绑定 → SGD 只第 1 步生效，之后是 `δ←clamp(δ−lr·sign(∇))` | 不改（作者样例就是这套代码），文档写清"不是标准 PGD" |
| L2 权重 | 代码 0.1，论文 Alg.1 把 L2 塞进 C3 与 β 共用 5e-3，Eq.1 又不含 L2 | 论文自身不自洽；保留代码值，卡片标注 |
| VITS 吃 16 kHz | `spectrogram_torch` 的 `sampling_rate` 参数没被使用 | 上游缺陷，保留 + 写局限 |
| config 的 α/β/λ/lr | 上游全硬编码，config 值是"只读镜像"，改了不起作用却会进指纹 | 已在注释里标"只读镜像"（本轮未重构） |

### 2.3 表格可达性

| 表 | 判定 | 理由 | 还差什么 |
|---|---|---|---|
| Table 1（SNR/PESQ/STOI 列） | **可达**（SNR 已能对齐） | 40 条 LibriTTS 抽样 RMS=0.0701，按官方 δ RMS 外推 SNR≈18.38 dB vs 论文 18.523 | 正在跑 20 条 × 500 步（约 2.5 h，`libritts24k_n20`） |
| Table 1（WER/SIM 六列） | **不可达** | 要"用保护后数据微调 6 个 TTS"→ 训练；Llasa-1B/8B 权重缺失；8 GB 显存不够 | 课程明确无需训练 → 报告写"不可复现 + 原因" |
| Table 2（零样本 TTS） | **不可达** | 7 个零样本 TTS 一个都没接；连 XTTS 单列都没实现 | 至少落地 XTTS-v2 才能有单列；否则仅写局限 |
| Table 4（消融，SNR 列） | **部分可达** | 4 个变体与论文一一对应，机制正确；但每条 430 s × 4 变体 × n≥10 ≈ 19 h | 已修 seed 混淆；建议 n=6、切片跑并说明 |
| Table 9/10/11、Fig 3 | **不可达** | 需 NeMo ASR / 被试 / 重放设备 | 不补 |

**关键**：论文 Table 1 的"有效性"（WER↑）与"音色"（SIM↓）两列是它真正的卖点，这两列 0 覆盖——报告里必须显式承认，否则会被问穿。

---

## 3. a009（Enkidu）

### 3.1 已对齐

- `frame_length=120`、`noise_level=0.4` 与论文 §5.1 一致（README/CLI 的 30/0.1 是错的，以论文为准）。
- 部署路径 `mask_ratio=0.0, random_offset=False` 与 Alg.2 的 `a=0` 一致；`core/enkidu.py` 零修改。
- 统一 16 kHz、不切片；UFP 是"一次优化、任意长度复用"（这就是它 RTC 低的来源）。

### 3.2 阻断项（本轮已修 3 条）

| # | 问题 | 状态 |
|---|---|---|
| 1 | 尾部 `(T mod 120)` 帧不加 δ（5.645 s 样本尾部 1.805 s 逐比特相同） | ✅ 已修（`_add_noise_full`），可用 `enkidu_full_coverage=False` 回退 |
| 2 | 数据是 24 个不同说话人 20/4 硬切，论文是单说话人 100 条 70/30 | ✅ 已修：`librispeech_spk4446_n100`（108 条取 100，70/30），已跑出新 run |
| 3 | SPR/DPR 从未计算，`spr_proxy` 是 (x,x̃) 自相似拒绝率 | ⚠️ 未修：没有 TTS 就算不出 SPR；只能改名 `self_reject_rate`，报告里禁止与 Table 2 的 100% 并列 |
| 4 | 同种子两次 fit 结果不同（cuDNN 非确定） | ⚠️ 未修：建议 `cudnn.deterministic=True` + 固定 A/B |
| 5 | 无 `‖δ‖≤ε` 约束，强度由"初值 + lr×步数"决定（max\|δ\|=5.86） | ⚠️ 未修：论文没给 ε；只能把 max\|δ\|/SNR 记为事实预算 |
| 6 | Wiener 平滑作用在整张谱上，论文 `FreqSmoother` 是对 δ 做 k=5 滑动平均 | ⚠️ 未修（改了就偏离上游） |

### 3.3 新 run：单说话人 70/30（`results/runs/2026-12-11T11-46-18_..._paper_spk4446/`）

| 指标 | 本组（noise 0.4, n=30 留出） | 论文 Table 2/4 |
|---|---|---|
| self_reject_rate | **0.70**（域内 0.871） | SPR 100% |
| SECS | 0.100 | — |
| STOI | **0.7925** | 0.71 |
| SNR | 3.74 dB | 未报 |
| WER（Whisper base） | 0.415 | 0.00% |
| RTC GPU / CPU（热） | 1.4e-2（含首次开销）/ 1.7e-3 | GPU <6e-4、CPU <1e-3 |

**结论**：换回单说话人后，跨说话人时 0% 的拒绝率变成 **70%**，方向与论文一致；剩下的差距是"δ 过强"（STOI 0.79 vs 0.71、WER 0.42 vs 0）——正好对应"没有范数约束"这条偏差。这是可写进报告的**有理有据的偏差分析**，也是 L4 改进的抓手。

---

## 4. a090（Code-Switching 匿名化）

### 4.1 现状（核查结论）

| 项 | 期望 | 实际 |
|---|---|---|
| 仓库 | `codeswitching@0e688e4` + 子模块 | 仓库在，但 **shallow depth=1**；`IMSToucan` 是 **0 文件空目录**（`tasks.py:70` 用了 `--no-recurse-submodules`） |
| 权重 | ToucanTTS/Vocoder/Aligner/embedding_gan + Whisper-large-v3 | `checkpoints/` 下 **一个都没有**；只有 whisper-base |
| 依赖 | transformers 4.47 + phonemizer/espeak + transphone… | 现有 4.44.2；`phonemizer` 实测 `RuntimeError: espeak not installed`，系统无 espeak-ng |
| 入口 | 单文件 wav | 上游只有批量 kaldi 目录入口；`speaker_anonymization.py:60` 还会 `KeyError('save_intermediate')`（7 个 config 都缺这个键） |
| adapter / 前端 | 必须有 | **都没有** |

### 4.2 可行性

- **推理链路可行**：链路只需要 `wav.scp/utt2spk/spk2gender` + 一段 16 k wav；语言切换作用在文本侧。绕过 pipeline 直接调 `ImsTTS.read_text` + `GANAnonymizer` + `WhisperASR` 封装约 60 行。
- **不可行的是评测**：Table 2/3/4 要 SEAME/MIAMI（授权）+ 半知情 ASV（要训练）。
- 工作量：**单条 wav 跑通 ≈ 2 天，接前端 5–7 天**；风险点是 espeak、子模块、`save_intermediate`。

### 4.3 建议（需要你拍板）

A. **真跑上游**（推荐）：D1 拉子模块 + 下 700 MB 权重 → D2 单文件封装 → D3-D4 adapter + 前端 → 48 h 硬闸门，跑不通按 `agent.md` 止损线降级为"仅推理 + 单页说明"。
B. 简化替代（音高/时长变换）：能演示但不是论文方法，必须标 `非论文方法`，拿不到"方法正确复现"分。
C. 换选题：11 天内重读论文 + 新 adapter + 评测 + 报告 + PPT，代价大于收益，不推荐。

---

## 5. 工程与交付（与 agent.md 契约的差距）

| 契约 | 现状 | 影响 |
|---|---|---|
| §4.2 Adapter `detect/timeline/DetectResult` | **全项目不存在**（grep 0 命中）；用"转写"顶替"检测" | 45 分主项的"检测"半边缺失；前端没有时间轴 |
| §4.3 `/api/detect` | 不存在 | 助教问"检测结果在哪"无法回答 |
| §4.3 "10 s ≤ 60 s" | a001 6.4 s → 427.8 s | 违反硬规则；前端必须降 epochs 或排队 |
| §4.3 `elapsed_ms`/`fingerprint` | 本轮已补 | — |
| §5.4 metrics schema | 缺 `git_sha`/`env_sha256`/`threshold`/`threshold_ref` | 数字缺 commit 钉子 |
| §5.6 parity | 本轮已修"空转通过" | 还需补 BER/detect 的 N/A 说明 |
| §5.7 参数集中 | 阈值 0.5、seed=0 散落 | 论文未规定值未进 config |
| §14 干净机器一次成功 | `.py310` 被 gitignore、`tasks.py:22` 硬编码 7890 代理、`requirements/lock.txt` 含 `file:///C:/Users/20106/...` | **助教按 README 跑必失败**——这是扣分红线，优先级应高于 a090 |

---

## 6. 下一步（按性价比排序）

1. **[今天]** 等 a001 `libritts24k_n20` 跑完（约 2.5 h），得到 LibriTTS 24 kHz 上 20 条的 SNR 均值 → Table 1 的 SNR 列从 n=1 升级为 n=20。
2. **[今天]** a009 用修好的 tail/RTC 重跑一次（约 35 min），替换旧 run；同时把 `spr_proxy` 改名。
3. **[明天]** 修 `make setup` 可移植性（代理改成可选、锁文件去绝对路径、`.py310` 引导脚本）——这条直接对应"扣分红线"。
4. **[明天]** 补 `/api/detect` + `DetectResult` + 前端时间轴（把 a009 的"逐段 SECS"和 a001 的"逐段 WER"做成 timeline），这是 45 分主项缺的那一半。
5. **[2 天]** a090 走 A 路线，48 h 闸门；跑不通立即降级并在报告写局限。
6. **[之后]** Table 4 消融（n=6）、Table 2 的 XTTS 单列（若环境允许）。

---

## 7. 未复验 / 待确认（不要当结论用）

- VITS 播种后是否完全消除跨进程差异（需两次独立进程 A/B）。
- `initialize()` 对 SNR/WER 的实际影响量级（机制确定，未量化）。
- targeted 模式端到端（要 24 次前向选目标说话人，单条 +30 s）。
- StyleTTS2 `style_encoder` 是否 100% 加载（`strict=False` 无日志）。
- 论文 §5.2.1 的 SPR 87.67% 与 Table 2 自算 81.84% 以谁为准。
- `deploy.md` 里 RTC 6.2e-4 的来源（无 run 支撑）。
