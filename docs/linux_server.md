# Linux 服务器复现环境（华为云 ECS）

> 目标：严格按论文口径（LibriTTS 随机 80/20、LibriTTS 24 kHz、ε=8/255、500 步、
> Whisper-medium 算 WER、PESQ 可算）在 Linux 上跑 a001，全部依赖装在服务器本地。

## 1. 机器

| 项 | 值 |
|---|---|
| 实例 | 华为云 ECS，8 vCPU / 15 GB 内存 / **无 GPU**（`lspci` 只有 Cirrus VGA） |
| 系统 | Ubuntu（glibc 2.x，python 3.10.12） |
| 磁盘 | `/` 59 GB（数据+权重约需 25 GB） |
| 公网 | `124.70.77.58`（22 / 8000 已放通） |

> 无 GPU 是硬约束：a001 单条 500 步 ≈ **15.5 min**（8 核算力），论文 4090 是 98 s。
> 全量 20% 测试集（LibriTTS train-clean-100 的 20% ≈ 6600 条）需要 **≈1700 小时**，
> 所以"严格协议 + 全量测试集"在这台机器上不可完成，只能按协议抽样并如实标注。

## 2. 一次性准备

```bash
# 1) 代码（本地 git bundle → 服务器 clone，见 deploy/server_setup.sh 注释）
git clone /opt/a001_repro.bundle /opt/e2e-repro
ln -sfn /opt/e2e/third_party /opt/e2e-repro/third_party
ln -sfn /opt/e2e/checkpoints /opt/e2e-repro/checkpoints

# 2) Python 环境（venv，不用系统 python）
bash /opt/e2e-repro/deploy/server_setup.sh     # 建 /opt/e2e-venv + torch-cpu + core.txt + pesq

# 3) 数据（论文口径：LibriTTS train/test/dev + CMU ARCTIC + THCHS30）
bash /opt/e2e-repro/deploy/server_data.sh

# 4) Whisper medium（论文 WER 用的就是 medium，不是 base）
/opt/e2e-venv/bin/python tools/download_data.py --only whisper_medium
```

## 3. 论文划分（80/20）

`tools/build_paper_split.py` 按论文 §4.1 实现"随机 80% 训练 / 20% 测试，验证集取训练集的 10%"：

```bash
/opt/e2e-venv/bin/python tools/build_paper_split.py \
  --src data/src/LibriTTS/train-clean-100 --name libritts_train100_80_20
/opt/e2e-venv/bin/python tools/build_paper_split.py --src data/src/arctic --name arctic_80_20
/opt/e2e-venv/bin/python tools/build_paper_split.py --src data/src/data_thchs30/data --name thchs30_80_20
```

产出 `data/manifests/<name>_{train,val,test}.jsonl`，行内 sha256/dur/sr/spk 固定，
`--seed 20251209` 保证两台机器同划分。

## 4. 评测（严格口径）

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
/opt/e2e-venv/bin/python tools/evaluate.py \
  --exp paper_table --manifest libritts_train100_80_20_test \
  --epochs 500 --device cpu --tag paper_libritts_full
```

- `PESQ`：环境里已装（Linux 可编译），`metrics.py` 会自动用它；
- `WER`：论文是 Whisper-**medium**；用 `E2E_WHISPER=medium` 切换（默认 base）；
- 结果落 `results/runs/<ts>_<sha>_a001_paper_table_paper_libritts_full/`。

## 5. 已知限制

1. 无 GPU → 全量测试集不可行（1700 h），只能抽样；
2. 论文 Table 1 的 WER/SIM 六列要"用保护后数据微调 6 个 TTS"，需要训练 → 不复现；
3. 论文的 6 个 TTS/7 个零样本 TTS 权重多数未发布或体积过大；
4. CPU 与 4090 的数值差异应 <1e-3 dB（同 float32、同权重），但耗时不可比。
