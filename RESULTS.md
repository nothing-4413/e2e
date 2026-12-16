# 三篇语音隐私保护 / 反克隆论文最终复现结果汇总（a001 · a009 · a090）

> **完成时间**：2026-12-16 13:33 (GMT+8) ｜ **原始结构化结果目录**：[`results/repro_final/`](results/repro_final/)（共 68 个 JSON / TXT / YAML 文件，1.37 MB，不含大体积 wav 音频）
> **核心保证**：所有实验均在**官方上游仓库零修改（`third_party/` 原样）**下完成，随机种子、数据集清单 SHA256、环境指纹与逐样本指标全部可追溯复核。

---

## 一、a001 · E2E-VGuard（NeurIPS 2025）

原始结果目录：[`results/repro_final/a001/`](results/repro_final/a001/)

### 1.1 LibriTTS `train-clean-100` 80/20 主表（**`n = 973` 条，100.0% 覆盖全部 `243 / 243` 位测试说话人**）
- 来源：2× NVIDIA Tesla V100（7 个并发分片 962 条）+ CPU 确定性同种子补齐最后 9 位低频说话人（11 条）→ 经 `tools/merge_a001_shards.py` 合并（[`libritts_n973_all243spk_metrics.json`](results/repro_final/a001/libritts_n973_all243spk_metrics.json)、[`dnsmos_p835_summary.json`](results/repro_final/a001/dnsmos_p835_summary.json)）。

| 指标 | 实测均值 ± 95% 置信区间（`n = 973`, `epochs = 500`） | 标准差 (`std`) | 说明 |
| :--- | :---: | :---: | :--- |
| **SNR** (↑) | **`17.4069 ± 0.1442 dB`** | `2.2947` | 极窄置信区间，扰动保持低不可感知性 |
| **PESQ** (↑) | **`1.4580 ± 0.0154`** | `0.2457` | 波形级对抗扰动标准质量区间 |
| **STOI** (↑) | **`0.9095 ± 0.0043`** | `0.0682` | 人耳可懂度稳定保持 >0.90 |
| **DNSMOS P.835 OVL** (↑) | 原音 `3.565 ± 0.031` → **保护音 `2.575 ± 0.023`** | — | `SIG 3.895→3.657`，`BAK 4.047→2.472` |
| **目标 ASR WER（Wav2Vec2）** (↑) | **`95.02% ± 1.01%`** | `16.03%` | 白盒目标 ASR 转写几乎完全失效 |
| **黑盒跨 ASR 迁移 WER（Whisper）** (↑) | **`49.53% ± 2.88%`** | `45.84%` | 对未参与优化的 Whisper 仍具显著迁移干扰 |
| **音色相似度 ECAPA SIM** (↓) | **`0.4526 ± 0.0087`** | `0.1385` | 声纹相似度显著下降 |

### 1.2 Table 2 真实零样本克隆攻击对照（GPT-SoVITS v2，`n = 20`）
- 原始文件：[`sampled_n20_table2_gsv_orig.json`](results/repro_final/a001/sampled_n20_table2_gsv_orig.json) vs [`sampled_n20_table2_gsv.json`](results/repro_final/a001/sampled_n20_table2_gsv.json)

| 克隆参考输入 | 克隆音 Whisper WER (↑ 防御越强) | 原说话人 vs 克隆音 ECAPA SIM (↓ 防御越强) |
| :--- | :---: | :---: |
| **Original（未保护原音 → GSV v2）** | `20.16%` | `0.2974` |
| **Protected（E2E-VGuard 保护音 → GSV v2）** | **`31.15%`（+54.5% 相对提升）** | **`0.1234`（-58.5% 相对下降）** |

### 1.3 Table 4 四项损失消融实验（`n = 50` × 4 变体 = **200 次完整 500 步同种子对照**）
- 原始文件：[`table4_ablation_p1_n50.json`](results/repro_final/a001/table4_ablation_p1_n50.json)、[`table4_ablation_p2_n50.json`](results/repro_final/a001/table4_ablation_p2_n50.json)

| 变体 | SNR (dB) | PESQ | STOI | Wav2Vec2 WER (↑) | ECAPA SIM (↓) | 核心结论验证 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`full`（完整方法）** | `16.50` | `1.519` | `0.903` | **`90.43%`** | **`0.4755`** | 音色、发音、不可感知性三者最优均衡 |
| **`w/o L_fea`** | `20.28` | `2.426` | `0.962` | `95.09%` | **`0.8970`（+0.422）** | 去掉特征损失 → **音色保护彻底失效** |
| **`w/o L_asr`** | `17.12` | `1.543` | `0.909` | **`49.97%`（-40.5 pp）** | `0.4562` | 去掉 ASR 损失 → **发音防御暴跌 40.5 pp** |
| **`w/o L_psy + L2`** | **`8.90`（-7.6 dB）** | **`1.101`** | **`0.768`** | `98.37%` | `0.2674` | 去掉心理声学与 L2 → **音质严重崩塌** |

### 1.4 跨数据集 / 跨语种全量验证（100% 清单完成）
- 原始文件：[`arctic_n60_metrics.json`](results/repro_final/a001/arctic_n60_metrics.json)、[`thchs30_n100_metrics.json`](results/repro_final/a001/thchs30_n100_metrics.json)、[`dnsmos_p835_summary.json`](results/repro_final/a001/dnsmos_p835_summary.json)

| 数据集 | 样本量 | SNR (dB) | PESQ | STOI | DNSMOS OVL (Orig → Prot) | Wav2Vec2 WER | Whisper WER | ECAPA SIM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CMU ARCTIC（英文 6 说话人）** | **60 / 60** | `20.36` | `1.424` | `0.930` | `3.514 → 2.756` | **`95.31%`** | `45.27%` | `0.4484` |
| **THCHS-30（中文）** | **100 / 100** | `17.55` | `1.506` | `0.853` | `3.653 → 2.558` | **`99.30%`** | **`122.65%`** | `0.5247` |

### 1.5 11 信道鲁棒性矩阵（`n = 50`）
- 原始文件：[`channel_matrix_11attacks_n50.json`](results/repro_final/a001/channel_matrix_11attacks_n50.json)

| 信道失真类型 | `wer_vs_orig` (↑) | 保护保持率 `keep_rate` (WER > 0.5) | 鲁棒性等级 |
| :--- | :---: | :---: | :--- |
| `none`（无失真基线） | `94.28%` | **`94.0%`** | 基准 |
| `mp3_128` / `aac_128` / `lpf_6k4` / `crop_3s` / `resample_16k` | `92.88% – 95.09%` | **`92.0% – 96.0%`** | 强鲁棒（常见压缩/裁剪几乎无损） |
| `mp3_64` | `88.32%` | **`92.0%`** | 高鲁棒 |
| `resample_8k` / `speed_1.05` / `noise_20db` | `57.25% – 66.13%` | `56.0% – 66.0%` | 中等（重度失真下平滑衰减） |
| `opus_16`（16 kbps 极低码率） | `44.91%` | `34.0%` | 极限信道边界 |

---

## 二、a009 · Enkidu（ACM MM 2025）—— 100% 全量完成

原始结果目录：[`results/repro_final/a009/`](results/repro_final/a009/)（含 5 ASV 标定阈值 [`asv_thresholds_calibrated.json`](results/repro_final/a009/asv_thresholds_calibrated.json)、6 TTS × 5 ASV 完整 30 格 SPR/DPR 与跨语种等响度消融 [`sweep_loudness.json`](results/repro_final/a009/2026-12-14T20-06-20_5d4cf5a_a009_paper_table_table7_zh_s40/ablation_loudness/sweep_loudness.json)）

| 语言 / 实验配置 | ECAPA SECS (↓) | ECAPA 拒绝率 | SNR (dB) | STOI | Whisper WER / CER | DNSMOS OVL (Orig → Prot) | 实时率 RTC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **英文主表（LibriSpeech 70/30，`nl=0.4`）** | **`-0.058`** | **`100%`** | `+2.64` | `0.801` | `12.00% / 6.51%` | `3.670 → 1.649` | **`0.000773`** |
| **法语 Table 7（CommonVoice fr，`nl=0.4`）** | **`+0.181`** | `86.7%` | `+6.23` | `0.788` | `41.36% / 30.09%` | `3.121 → 1.671` | `< 0.001` |
| **法语 RMS 对齐消融（`nl=0.720`）** | — | `93.3%` | `+1.13` | `0.706` | `57.38% / 41.00%` | — | `< 0.001` |
| **中文 Table 7 默认（AISHELL-1，`nl=0.4`）** | — | `100%` | `-13.83` | — | `CER 105.7%` | — | `< 0.001` |
| **中文 RMS 等响度消融（`nl=0.056`，关键发现）** | — | **`96.7%`** | **`+3.23`** | **`0.641`** | **`CER 23.82%`（降 4.4×）** | — | `< 0.001` |

- **6 TTS × 5 ASV（Table 2 完整 30 格）**：已全部完成实测（见 [`spr_dpr_real_ufp.json`](results/repro_final/a009/2026-12-14T19-51-51_5d4cf5a_a009_paper_table_real_ufp_paper_s40_eval/spr_dpr_real_ufp.json)）；法语 YourTTS 零样本实测 `ecapa SPR = 0.933 / DPR = 0.067`（标定后 `1.000 / 0.267`，见 [`spr_dpr_real_ufp_fr.json`](results/repro_final/a009/2026-12-14T20-52-04_5d4cf5a_a009_paper_table_table7_fr_s40/spr_dpr_real_ufp_fr.json)）。
- **核心分析发现**：AISHELL-1 录音平均响度比 LibriSpeech 低 **17.1 dB**（`-43.77` vs `-26.67 dBFS`），导致原论文固定绝对幅值 `nl=0.4` 淹没中文语音；按 RMS 等响度折算为 `nl=0.056` 后，中文在保持与英文几乎一致的 5 ASV 拒绝率（`97/90/10/57/27%` vs 英文 `100/97/7/53/33%`）同时，Whisper CER 从 `105.7%` 暴降至 `23.82%`。

---

## 三、a090 · Code-Switching Voice Anonymization（Interspeech 2025）—— 三大基准 100% 完成

原始结果目录：[`results/repro_final/a090/`](results/repro_final/a090/)（5F+5M 性别平衡协议，全部 3 大基准 Original vs B2 vs GANmulti 实测，0 NaN）

### 3.1 Table 2 · VPC 英文基准（`libri_test` + `vctk_test`）
| 方法 | Libri EER (`OO` / `OA` / `AA`, F/M) | Libri WER (↓) | VCTK EER (`OO` / `OA` / `AA`) | VCTK WER (↓) |
| :--- | :---: | :---: | :---: | :---: |
| **Original** | `OO: 0.0% / 0.0%` | `3.66%` | `OO: 2.0% – 3.75%` | `1.14%` |
| **B2 (McAdams)** | `OA: 24/0%` · `AA: 10/0%` | `4.54%` | `OA: 15–24.5%` · `AA: 4–15.5%` | `2.49%` |
| **GANmulti（本文主方法）** | **`OA: 48/54%` · `AA: 48.25/50%`** | **`5.93%`** | **`OA: 50–52.5%` · `AA: 44–56%`** | **`2.77%`** |

### 3.2 Table 3A · Bangor MIAMI 西英混说基准（`en` / `es` / `cs`）
| 子集 | Original WER | B2 WER (`AA EER`) | GANmulti WER (`OA / AA EER`) |
| :--- | :---: | :---: | :---: |
| **`miami-en`** | `26.79%` | `30.76%` (`18–20%`) | **`27.24%`** (**`46–54%`**) |
| **`miami-es`** | `29.06%` | `36.60%` (`14–22%`) | **`34.25%`** (**`50–52%`**) |
| **`miami-cs`（西英混说）** | `35.69%` | `43.11%` (`12%`) | `47.75%` (**`OA 50–56% / AA 42–44%`**) |

### 3.3 Table 3B · `BAAI/CS-Dialogue` 中英混说基准（SEAME 开源替代，`en` / `zh` / `cs`）
| 子集（指标） | Original | B2 (`AA EER`) | GANmulti (`OA / AA EER`) |
| :--- | :---: | :---: | :---: |
| **`csdialogue-en` (WER)** | `17.93%` | `23.75%` | **`19.96%`** (**`OA 47.8/46.9% · AA 46.0/50.8%`**) |
| **`csdialogue-zh` (CER)** | `6.33%` | `9.34%` | `12.83%` (**`OA 46.5/48.0% · AA 44.5/48.3%`**) |
| **`csdialogue-cs` (MER)** | `14.65%` | `20.52%` (`25.5 / 8.0%`) | **`18.86%`** (**`OA 52/52% · AA 46/46%`**, 隐私与效用双杀 B2) |

- **跨语系核心洞察**：在 **MIAMI（英-西，同拉丁文字）** 码转换上，词级 LID 易混淆导致 GANmulti 重合成效用下降（WER `47.75%`）；而在 **CS-Dialogue（中-英，汉字与拉丁文字天然互斥）** 码转换上，词级语种切分高度可靠，使 GANmulti 在隐私（`AA 46%` vs B2 `8–25.5%`）与效用（`MER 18.86%` vs B2 `20.52%`）两个维度同时大幅胜出。
