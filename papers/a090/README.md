# a090 / Code-Switching Voice Anonymization —— 未接入（占位）

| 项 | 值 |
| --- | --- |
| 论文 | First Steps Towards Voice Anonymization for Code-Switching Speech（Interspeech 2025） |
| 官方仓库 | https://github.com/DigitalPhonetics/speaker-anonymization（**必须切 `codeswitching` 分支**，并 `--recurse-submodules`） |
| 能力集（预期） | `{protect}`（整段重合成，无检测） |
| 状态 | ⬜ 未 clone、未跑通 |

接入前必须核实（交接文档 §2.2 标注为"来自检索、尚未实测"）：

1. 入口是 `run_anonymization.py` / `run_evaluation.py` / `run_prepare_data.py`？单条野生 wav 能否直接调用（大概率要自己包一层）；
2. 权重靠 GitHub Releases 直链（IMS-Toucan v2.5 的 5 个 pt + VoicePAT 的 `pre_eval_models.zip`），国内需代理；
3. 依赖 `IMS-Toucan` 子模块 + `Whisper-large-v3`（约 3 GB），显存需求要实测；
4. **指标口径不同**：整段重合成后波形不对齐，PESQ/SNR 无意义，只能用 MOS/UTMOS + 声纹相似度 + WER。
   因此 a090 的 `repro.md` 不能套用 a001 的表结构。

接入后在此补 `card.md` / `notes.md` / `repro.md`，并更新 `src/plugins/README.md` 的状态表。
