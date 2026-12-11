# 数据与权清单（2026-12-11 实盘）

> 位置：数据集在 `data/src/`（gitignore），权重在 `checkpoints/`（gitignore），
> 清单在 `data/manifests/*.jsonl`（入库，sha256 固定）。
> 自检：`python tools/check_env.py`（环境 + 数据 + 权重一次看完）。

## 1. 数据集

| 数据集 | 位置 | 规模 | 用途 | 来源 |
|---|---|---|---|---|
| LibriTTS test-clean | `data/src/LibriTTS/test-clean` | 4837 条 / 39 spk / 24 kHz | a001 Table 1 主实验 | OpenSLR 60（1.23 GB） |
| LibriTTS dev-clean | `data/src/LibriTTS/dev-clean` | — | a001 验证 | OpenSLR 60（1.29 GB） |
| LibriSpeech test-clean | `data/src/LibriSpeech/test-clean` | 2620 条 / 40 spk / 16 kHz | a009 跨说话人 | OpenSLR 12（347 MB） |
| LibriSpeech dev-clean | `data/src/LibriSpeech/dev-clean` | — | a009 | OpenSLR 12（338 MB） |
| **LibriSpeech train-clean-100** | `data/src/LibriSpeech/train-clean-100` | 只解出说话人 **4014**（165 条） | a009 论文口径：单说话人 100 条 70/30 | OpenSLR 12（6.39 GB） |
| **CMU ARCTIC** | `data/src/arctic/{bdl,slt,clb,rms,awb,jmk}` | 6 spk × ~1132 条 / 16 kHz | a001 Figure 4a 多说话人 | festvox packed（每个 ~75 MB） |
| **THCHS30** | `data/src/data_thchs30/data` | 13388 条 / 中文多说话人 / 16 kHz | a001 Figure 4b | OpenSLR 18（6.45 GB） |

下载命令：

```powershell
python tasks.py setup                 # 或只拉数据/权重
python tools/download_data.py --group data            # LibriTTS/LibriSpeech（不含大件）
python tools/download_data.py --only thchs30,librispeech_train100
python tools/fetch_arctic.py          # CMU ARCTIC 6 个说话人
```

## 2. 评测划分（manifest，入库）

| manifest | 行数 | 划分 | 用途 |
|---|---|---|---|
| `libritts_subset.jsonl` | 24 | test | 仓库自带的 16 kHz 样例（旧口径，仅兼容） |
| `libritts_test_n100.jsonl` | 100 | test | LibriTTS 24 kHz 全量抽样 |
| **`libritts_4to8s_n20.jsonl`** | 20 | test（19 spk，4–8 s，RMS 0.0616） | **a001 Table 1 的 n=20 复跑** |
| `librispeech_spk4446_n100.jsonl` | 100 | 70/30 | a009 第一版单说话人（test-clean） |
| **`librispeech_train100_spk4014_n100.jsonl`** | 100 | 70/30 | **a009 论文口径（train-clean-100）** |
| **`arctic_6spk_n60.jsonl`** | 60 | test | a001 Figure 4a（6 说话人 × 10 条） |
| **`thchs30_n100.jsonl`** | 100 | test | a001 Figure 4b（中文多说话人抽样） |

生成：`python tools/build_split.py --src <dir> [--min-dur 4 --max-dur 8] [--stride 60] [--n 20] [--train-ratio 0.7] --out <name>`
规则：按 path 升序、sha256 入库、划分只依赖排序（两台机器同 hash）。

## 3. 权重

| 组 | 内容 | 大小 |
|---|---|---|
| a001 主干 | VITS / GPT-SoVITS / StyleTTS2 / CosyVoice-CAM++ / WavLM / wav2vec2 | 2.0 GB |
| 声纹 | ECAPA / X-Vector / ResNet / Cam++ / ERes2Net | 0.4 GB |
| Whisper | base / large-v3 | 3.1 GB |
| a009 | UFP 缓存（`checkpoints/a009/`，另有 `.cache/a009/` 按 manifest tag 区分） | 0.4 MB |
| a090 | ToucanTTS / Vocoder / Aligner / embedding_gan | 0.5 GB |
| XTTS-v2（可选） | model.pth + config/vocab/speakers | 1.87 GB |
| **GSV 克隆辅助** | `third_party/E2E-VGuard/tts_models/gsv/GPT_SoVITS/pretrained_models/` 下 chinese-hubert-base（378 MB）+ chinese-roberta-wwm-ext-large（1.31 GB）+ 各自 config/vocab/preprocessor | 1.7 GB |

nltk 数据（g2p_en 用）：`.cache/nltk/{corpora,taggers,tokenizers}`，约 17 MB，来源 NLTK gh-pages。
下载：`python tools/download_data.py --only gsv_hubert,gsv_hubert_cfg,gsv_bert,gsv_bert_cfg` 再补
`config.json`/`vocab.txt`/`preprocessor_config.json`（脚本 HEAD 拿不到大小的三个小文件，直接 requests 拉）。

校验：`python tools/check_weights.py`（覆盖 30 项，含 XTTS 精确字节数）。

## 4. 缺口（明确不做）

| 缺 | 原因 |
|---|---|
| LibriTTS train-clean-100（7.72 GB） | 只用于微调 TTS，课程不训练 |
| SEAME / MIAMI | 授权数据 |
| 6 个微调后的 TTS / 基线方法权重 | 论文未发布 |
| 6 个 TTS 的克隆音频真值 | 不存在，需自己跑 TTS |
| AISHELL / CommonVoice / VCTK | 只影响 a009 Table 7 与 a090 Table 2，性价比低 |
