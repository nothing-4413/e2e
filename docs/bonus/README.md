# 加分项证据包（L1 → L4）

> 对应课件"加分项（累积，最高 15 分）"的递进链：发现问题(+3) → 控制变量证明(+4) → 机理分析(+3) → 改进验证(+5)。
> 本仓库把 L1/L2/L3 的**可执行部分**都做成了脚本，L4 只给方向（没有验证就不写"有效"）。

## L1 真实场景失效案例（+3）

**场景**：社交平台对语音做二次压缩/降采样。论文只测单点失真（MP3、滤波、重采样），
没测"微信 8 kbps Opus / 8 kHz 重采样 / 6.4 kHz 低通"这种组合链路。

**可复现命令**

```bash
python tasks.py matrix --limit 1          # 11 种攻击 × 同一批样本
python tools/band_analysis.py --clean <original.wav> --protected <protected.wav> --out results/cases/band
```

**产物**

| 文件 | 说明 |
| --- | --- |
| `results/runs/<ts>_<sha>_a001_matrix/metrics.json` 的 `conditions[]` | 每种攻击的 `wer_vs_orig` / `wer_vs_target` / `keep_rate` |
| `results/cases/demo_band/bands.png` | 8 个频带的扰动存活率 |

**判据**：`keep_rate`（攻击后 ASR 转写仍与原文不同的比例）明显低于 `none`，且不是单条样本导致。

## L2 控制变量矩阵（+4）

- 自变量：攻击 ∈ {none, mp3_128, mp3_64, aac_128, opus_16, resample_16k, resample_8k, noise_20db, lpf_6k4, speed_1.05, crop_3s}
- 控制：同一 manifest（`data/manifests/libritts_subset.jsonl`，sha256 固定）、同一 seed 策略、同一保护轮数
- 因变量：`wer_vs_orig`（保护有效性）、`wer_vs_target`（目标文本是否仍成立）、`keep_rate`、攻击后 SNR
- 产出：`metrics.json` +（可选）折线图

**与论文 Table 5 的差别**：论文的 WER/SIM 是"合成语音"的指标（需要微调 TTS）；我们改用 **ASR 侧的直接证据**，
口径更窄但不需要训练。报告里必须写清这一点（repro.md D013）。

## L3 机理分析（+3）

`bands.png` 回答两个问题：

1. 扰动一开始落在哪些频带？（`base / base.sum()`，柱子图）
2. 攻击后每个频带还剩多少？（`δ_attack / δ_clean`，折线图）

**已经能看到的结论（demo 样例）**：
MP3 128 k 保留约 90% 扰动能量；8 kHz 重采样只剩约 64%；6.4 kHz 低通剩约 83%；
Opus 16 kbps 的残差被编码噪声主导（>100%，说明"扰动"已经不是原来的扰动，而是编码失真）。

**待补**：错位扫描（把受保护音频整体平移 0.1/0.5/1 s 后再检测）——论文提到同步敏感，但没给曲线。

## L4 改进（+5，**未验证**）

候选（按成本排序），目前只有设计，没有实现：

1. **检测端 TTA**：对受保护音频做 ±0.2 s 平移/多窗平均后重算 ASR loss，判断保护是否被信道破坏（最便宜）；
2. **多频带冗余**：把目标文本拆成 2 份，分别优化到 <4 kHz 与 4–8 kHz 两个频带（抵抗低通/重采样）；
3. **可微攻击链（EoT）**：优化时每步随机施加 MP3/重采样近似，让扰动天然抗压缩；
4. **周期导频 + 互相关同步**：对付剪辑/变速。

**判据（若做）**：≥2 类攻击的 `keep_rate` 提升 ≥15 个百分点，且 SNR 下降 ≤1 dB，并诚实列出仍然失败的攻击。
