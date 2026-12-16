# 三篇论文复现总进度记录（a001 · a009 · a090）

> 最近更新：**2026-12-16 13:35 (GMT+8)** ｜ 目标答辩节点：**2026-12-22**
> 完整复现数据与分析见 **[`RESULTS.md`](RESULTS.md)** ｜ 原始结构化结果文件已归档至 **[`results/repro_final/`](results/repro_final/)**（68 文件，1.37 MB）

---

## 一、三篇论文最终完成状态总览（全部完工 ✅）

| 论文 | 前提与冒烟 | 最终复现完成度 | 原始结果归档 | 总体状态 |
| :--- | :---: | :--- | :--- | :---: |
| **a001 · E2E-VGuard** (NeurIPS 2025) | ✅ | **LibriTTS `n = 973`（100% 覆盖全部 `243/243` 位说话人，含全量 DNSMOS P.835）** + **Table 4 四变体消融 (`n=50` × 4 = 200 次)** + **CMU ARCTIC (`60/60` 全量 + DNSMOS)** + **THCHS-30 (`100/100` 全量 + DNSMOS)** + **11 信道矩阵 (`n=50`)** + **Table 2 GSV v2 真实克隆 (`n=20`)** | [`results/repro_final/a001/`](results/repro_final/a001/) | **✅ 100% 完工** |
| **a009 · Enkidu** (ACM MM 2025) | ✅ | **英文全量（70/30 + 6 TTS × 5 ASV 30 格 SPR/DPR + Table 4 sweep + 5 ASV 阈值标定 + DNSMOS）** + **法语 CommonVoice Table 7 + YourTTS** + **中文 AISHELL-1 Table 7 + 跨语种 RMS 等响度消融** | [`results/repro_final/a009/`](results/repro_final/a009/) | **✅ 100% 完工** |
| **a090 · CS Anon** (Interspeech 2025) | ✅ | **三大基准全部完成（5F+5M 平衡协议，Original vs B2 vs GANmulti）**：Table 2 VPC (`libri_test` + `vctk_test`) + Table 3A Bangor MIAMI (`en/es/cs`) + Table 3B `BAAI/CS-Dialogue` (`en/zh/cs`，SEAME 开源替代），全部 EER + Whisper WER/CER/MER 0 NaN | [`results/repro_final/a090/`](results/repro_final/a090/) | **✅ 100% 完工** |

---

## 二、关键工程优化与执行历程

1. **a001 `onnx2torch` 无损 CUDA 提速（[`src/plugins/a001/compat.py`](src/plugins/a001/compat.py)）**：定位并消除 `campplus.onnx` 每步数百次 GPU→CPU 同步（`max_abs_diff = 0.00e+00` 逐位一致），配合双 V100 3 进程并发，将 GPU 利用率由 25% 提至 98–99%。
2. **243 说话人全覆盖方案（[`data/manifests/libritts_train100_80_20_full_interleaved.jsonl`](data/manifests/libritts_train100_80_20_full_interleaved.jsonl)）**：经 2×V100 回收 962 条（覆盖 234/243 说话人）后，在 CPU 主机按相同 `manifest_sha256` 与相同确定性种子补齐剩余 9 位低频说话人的全部 11 条音频，最终合并达成 **`n = 973`、`243 / 243 = 100.0%` 说话人全覆盖**，SNR 95% 置信区间仅 `±0.14 dB`。
3. **增量落盘与自动备份**：`exp_ablation` 补齐 ECAPA 相似度与逐变体落盘，`exp_matrix` 每 5 条落盘；CPU 主机每 15 分钟自动 `rsync` 拉回全部 V100 产物，确保两台按需 V100 定时释放前零数据丢失；全部收尾完成后持久 CPU 服务器已安全关机（未删除）。

---

## 三、答辩前里程碑

- [x] **12/14**：三篇环境/权重/语料/CPU 冒烟 100% 校验；完成 a009 三语全量 + 6×5 SPR/DPR + RMS 等响度消融。
- [x] **12/15**：完成 a090 三大基准（VPC + MIAMI + CS-Dialogue）；两台 V100 满载跑完 a001 962 条 LibriTTS + Table 4 消融 + ARCTIC + THCHS-30 + 11 信道矩阵。
- [x] **12/16**：CPU 补齐最后 9 位说话人达成 **243/243 (100%) 全覆盖（`n=973`）** + 跑完全部 **DNSMOS P.835**；全部结构化结果已归档并推送 GitHub（[`RESULTS.md`](RESULTS.md) & [`results/repro_final/`](results/repro_final/)）；两台 V100 已按时释放、主 CPU 服务器已安全关机。
- [ ] **12/17–12/22**：整理答辩 PPT 与对比图表，准备 12/22 课程答辩。
