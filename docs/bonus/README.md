# 三篇论文 +15 分加分项完整闭环（L1 → L4，BX-0 ~ BX-7）

> **顶层主线**：《走出干净实验室假设：主动语音隐私保护三大流派（波形微扰 `a001` / 频域补丁 `a009` / 重合成匿名 `a090`）在“社交有损信道 + 攻击者降噪清洗 + 多语混说业务”真实链路下的脆弱性剪刀差、频域/级联机理与零额外在线开销增强》。
>
> **工程约束**：保持 `third_party/` 零修改；所有新增算子与模块均配备单元测试（`tests/test_bonus.py`）；批处理脚本（`deploy/run_bonus_all.sh`）遵守顶部 `gpus=(...)` 数组与 `run_logged` 干净日志规范。

---

## 1. 模块与任务清单（BX-0 ~ BX-7）

| 编号 | 层级 | 核心实现与脚本 | 当前状态 | 产物路径 |
| :---: | :---: | :--- | :---: | :--- |
| **BX-0** | 底座 | `src/core/attacks.py` 新增纯 numpy/scipy 谱门限降噪 `sg_denoise` 与 Opus 5 档码率梯度 `opus_{64,32,24,16,8}` | ✅ 代码+单测通过 | `src/core/attacks.py`, `tests/test_bonus.py` |
| **BX-1** | L1 (+3) | 4 组真实失效案例（微信 Opus / 克隆前降噪 / 混说 CSP 清零 / 跨 ASR 失配） | ✅ Case 4 已从 n=973 实测提取；Case 1–3 待服务器生成音频对 | `results/bonus/l1_failure_cases/case4_cross_asr_a001.json` |
| **BX-2** | L2 (+4) | `tools/eval_bonus_matrix.py`：复用 P0 受保护 wav，拉通 `a001 / a009 (M0..M3) / a090` × 12 信道，自动绘制剪刀差与 Opus 曲线 | ✅ 脚本+绘图就绪（`a001` 11 信道 `n=50` 已实测） | `results/bonus/fig_a001_channel_and_ablation.png`、`results/bonus/l2_cross_channel_matrix.json` |
| **BX-3A** | L1+L2 | `tools/evaluate_a009.py` 新增 `--load-ufp` / `--align` 支持跨说话人冷启动；三语 EN/FR/ZH 滑坡与 RMS 响度消融汇总 | ✅ 三语汇总+图已完成；冷启动待 CPU 跑 10 min | `results/bonus/l2_a009_multilingual_summary.json`、`results/bonus/fig_a009_multilingual_loudness.png` |
| **BX-3B** | L1+L2 | `a001` 跨后台 ASR 失配定量分析（`n=973`, 243/243 说话人全覆盖） | ✅ 已完成并出图 B4 | `results/bonus/l2_cross_asr_a001.json`、`results/bonus/fig_b4_cross_asr_a001.png` |
| **BX-3C / BX-5** | L2+L3 | `tools/a090_csp_analysis.py`：中英混说 `CSP / 清零率 / EN-Token Recall / MER` 统计 + Oracle Gold 误差正交拆解 | ✅ 脚本+单测通过，待跑 CS-Dialogue & 野生集 | `results/bonus/l4_a090_cs_guard.json` |
| **BX-4** | L3 (+3) | `tools/band_analysis.py` 升级支持 `--sr 16000\|24000` 自适应 8 频带、多样本 `--manifest` 均值±标准差，以及静音帧噪声模板暴露测定 | ✅ 代码+单测通过（验证门控降静音泄露 >15 dB） | `results/bonus/bands_*/{bands.json,bands.png,l3_silence_exposure.json}` |
| **BX-6** | L4 (+5 主线) | **`Enkidu-Plus`** (`src/plugins/a009/{paper_align.py,adapter.py}`)：余弦滚降 `300–3600 Hz` 共振峰掩码 + 无参数语音能量包络门控 `g(t)` + 离线可微信道 EoT（支持 `paper / paper_band / paper_band_gate / paper_plus` 四级递进消融，在线 0 神经网络） | ✅ 代码+单测全绿，待 CPU 跑 30 min 消融 | `deploy/run_bonus_all.sh` |
| **BX-7** | L4 (+5 辅线) | **`CS-Guard-Anon`** (`tools/a090_asr_shim.py` + `src/plugins/a090/engine.py`)：`A090_CS_ENHANCE=1` 解锁混说双语防意译 Few-Shot Prompt + `temperature=0.0` + `condition_on_previous_text=False`；配套 `tools/visualize_a090.py` 三联重合成语谱+F0图 | ✅ 代码+单测全绿，待 AutoDL 完工后 3 分钟跑完 | `tools/a090_csp_analysis.py`、`tools/visualize_a090.py` |

---

## 2. 已落盘的零算力硬核实测证据（来自 `results/repro_final/`）

### 2.1 `BX-3B`：`a001` 跨后台 ASR 失配（LibriTTS `n=973`, 243/243 说话人）
- **目标后台 `Wav2Vec2-base`**：平均 WER = **`95.02%`**（中位数 `100.0%`），防御保持率（`WER > 50%`）= **`97.53%`**；
- **未知后台 `Whisper`（同一批 973 条受保护音频）**：平均 WER 骤降至 **`49.53%`**（中位数 `40.0%`），防御保持率暴跌至 **`38.95%`**（**净掉点 `-58.58` 个百分点**！）；
- **`23.33%`（227/973）** 样本在 Whisper 下 `WER < 20%`，**`131` 条（`13.46%`）** 出现极端失配（`Wav2Vec2 WER ≥ 90%` 完全乱码，而 `Whisper WER ≤ 15%` 几乎原文复原）。典型样例见 `results/bonus/l1_failure_cases/case4_cross_asr_a001.json`（如 `#1400` 5.73s 音频 `Wav2Vec2 WER = 100%` vs `Whisper WER = 0.0%`）。

### 2.2 `a001` 11 种信道矩阵（LibriTTS `n=50`）
- 干净基线 `keep_rate = 94%`（`WER = 94.3%`），`mp3_128 = 96%`，`aac_128 = 94%`；
- 经 `resample_8k` 跌至 **`64%`**，`noise_20db` 跌至 **`56%`**，经微信语音近似 **`opus_16` 断崖暴跌至 `34%`**（`-60 pp`，`WER` 从 `94.3%` 跌至 `44.9%`）。

### 2.3 `BX-3A (Part 2)`：`a009` 三语音质滑坡与 RMS 响度恢复
- 固定 `noise_level = 0.4` 下：英文 `SNR = +2.64 dB, STOI = 0.801, DNSMOS OVRL = 2.02`；中文 AISHELL-1 因原语料 RMS 响度低约 `16 dB`，同档位 `SNR` 骤降至 **`-13.83 dB`, `STOI = 0.308`, `DNSMOS OVRL = 1.07`**；
- 按 RMS 等比回缩至 **`η = 0.056–0.08`** 后，中文 `STOI` 迅速恢复至 **`0.62–0.70`** 且 `ECAPA` 拒绝率仍达 **`93.3%–100%`**，同时 L4 `Enkidu-Plus` 的能量门控 `g(t)` 将进一步消除静音段底噪。

---

## 3. 一键复现命令

```bash
# 1. 运行全套单元测试（含 BX-0 ~ BX-7 全部算子与消融逻辑验证）
pytest -q tests

# 2. 零算力重建三篇权威基线 JSON、效率对比表与已实测高清图集
python tools/build_bonus_zero_compute.py

# 3. 在服务器上一键跑完 BX-6 (Enkidu-Plus) + BX-2 (12信道矩阵) + BX-3A (冷启动) + BX-4 (频带与静音暴露) + BX-7 (CS-Guard-Anon)
bash deploy/run_bonus_all.sh
```
