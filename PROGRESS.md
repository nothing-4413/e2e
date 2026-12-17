# 三篇论文复现与 +15 分加分项总进度记录（a001 · a009 · a090）

> 最近更新：**2026-12-17 14:35 (GMT+8)** ｜ 目标答辩节点：**2026-12-22**
> 完整复现数据与分析见 **[`RESULTS.md`](RESULTS.md)** ｜ 加分项总报告见 **[`docs/bonus/README.md`](docs/bonus/README.md)**
> 原始结果归档：**[`results/repro_final/`](results/repro_final/)** + **[`results/bonus/`](results/bonus/)** + **[`results/demo_samples/a090/`](results/demo_samples/a090/)**

---

## 一、三篇论文 + 加分项最终完成状态总览（全部 100% 完工 ✅）

| 模块 | 前提与单测 | 最终完成度 | 原始结果归档 | 总体状态 |
| :--- | :---: | :--- | :--- | :---: |
| **a001 · E2E-VGuard** (NeurIPS 2025) | ✅ | **LibriTTS `n = 973`（100% 覆盖 `243/243` 位说话人 + 全量 DNSMOS P.835）** + **Table 4 四变体消融 (`n=50×4`)** + **CMU ARCTIC (`60/60`)** + **THCHS-30 (`100/100`)** + **11 信道矩阵 (`n=50`)** + **Table 2 GSV v2 克隆 (`n=20`)** | [`results/repro_final/a001/`](results/repro_final/a001/) | **✅ 100% 完工** |
| **a009 · Enkidu** (ACM MM 2025) | ✅ | **英文全量（70/30 + 6 TTS × 5 ASV 30 格 SPR/DPR + Table 4 sweep + 5 ASV 阈值标定 + DNSMOS）** + **法语 CommonVoice Table 7 + YourTTS** + **中文 AISHELL-1 Table 7 + 跨语种 RMS 等响度消融** | [`results/repro_final/a009/`](results/repro_final/a009/) | **✅ 100% 完工** |
| **a090 · CS Anon** (Interspeech 2025) | ✅ | **4 大全量基准共 29,735 条（RTX 4090 全量实测，15 份官方 `results.txt`）**：`libri_test` (3,519) + `vctk_test` (12,471) + `Bangor MIAMI` (7,524 + `GANmono-en/es`) + `BAAI/CS-Dialogue` (6,221 + `GANmono-en`) + 6 条全量试听样音 | [`results/repro_final/a090_full/`](results/repro_final/a090_full/)<br>[`results/demo_samples/a090/`](results/demo_samples/a090/) | **✅ 100% 完工** |
| **+15 分加分项闭环 (L1 → L4, BX-0 ~ BX-7)** | ✅ (49/49) | **BX-0** (`sg_denoise` + Opus 5 档) + **BX-1** (4 组失效案例与试听 WAV) + **BX-2** (三篇 × 12 信道矩阵 + 图 B1) + **BX-3A/3B** (冷启动 + `n=973` 跨 ASR 失配 + 图 B4) + **BX-4/5** (频带/静音暴露 + Oracle 误差拆解 + 图 B2) + **BX-6 `Enkidu-Plus`** (四级消融 + 中文回升) + **BX-7 `CS-Guard-Anon`** (`CSP` 清零砍半 + 图 B3 + 重合成语谱图) | [`results/bonus/`](results/bonus/)<br>[`docs/bonus/README.md`](docs/bonus/README.md) | **✅ 100% 完工** |

---

## 二、答辩前里程碑

- [x] **12/14**：三篇环境/权重/语料/CPU 冒烟 100% 校验；完成 a009 三语全量 + 6×5 SPR/DPR + RMS 等响度消融。
- [x] **12/15**：完成 a090 5F+5M 三大基准；双 V100 跑完 a001 962 条 LibriTTS + Table 4 消融 + ARCTIC + THCHS-30 + 11 信道矩阵。
- [x] **12/16**：补齐 a001 最后 9 位说话人达成 **243/243 (100%) 全覆盖（`n=973`）+ DNSMOS**；完成本地全部加分项代码/单测/基线，并在华为云 CPU 机跑完 **BX-6 `Enkidu-Plus` + BX-2 12 信道矩阵 + BX-3A 冷启动 + BX-4 频带与静音暴露** 后安全关机停费。
- [x] **12/17**：AutoDL RTX 4090 完成 **a090 全部 4 大全量基准（29,735 条）+ `GANmono` 消融 + 6 条试听样音 + BX-5/7 `CS-Guard-Anon`（50 条混说）+ 2 张重合成三联语谱图**，全部拉回本地并推送 GitHub；完成三篇分包去重模型权重归档（12.33 GB，含 SHA256 与还原指南）并上传百度网盘写入 [`README.md`](README.md)。
- [ ] **12/18–12/22**：在线演示前端 PR、课程报告撰写与 9 分钟答辩 PPT，冲刺 12/22 结题答辩。
