# a009 / Enkidu —— 未接入（占位）

| 项 | 值 |
| --- | --- |
| 论文 | Enkidu: Universal Frequential Perturbation for Real-Time Audio Privacy Protection against Voice Deepfakes（ACM MM 2025） |
| 官方仓库 | https://github.com/NoobCodeNameless/Enkidu |
| 能力集（预期） | `{protect}` |
| 状态 | ⬜ 未 clone、未跑通 |

接入前必须核实（交接文档 §2.2 标注为"来自检索、尚未实测"）：

1. 仓库**不提供扰动权重**，要自己用几十条语音优化 40–50 步生成 UFP —— 这属于"推理期优化"还是"训练"？
   课程允许"无需训练"，但需要先确认它的 40–50 步优化是否等价于本仓库 a001 的 PGD 保护流程（如果是，可按 a001 的方式包装）；
2. UFP 是"说话人相关"还是"通用"？决定前端是否需要"先注册说话人"这一步；
3. `torch==2.4.0` + `speechbrain==1.0.0` 与本仓库 a001 的 `torch==2.3.0` 是否冲突（同环境能否共存）。

接入后在此补 `card.md` / `notes.md` / `repro.md`，并更新 `src/plugins/README.md` 的状态表。
