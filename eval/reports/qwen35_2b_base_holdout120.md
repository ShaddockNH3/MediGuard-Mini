# MediGuard-Mini HF 离线评测：Qwen/Qwen3.5-2B

- **考卷**：`holdout_blind.jsonl`（120 条，总耗时 104.35s，batch=8）

| 指标 | 实测值 |
| :--- | :--- |
| JSON 合法率 | 75.8% |
| Schema 合法率 | 75.8% |
| 急危红旗召回率 | N/A (0/0) |
| 正常误报 RED 率 | 44.8% |
| 科室准确度 | 35.2% |
| 错科拦截 F1 | 43.5% |
| 合规洁净率 | 100.0% |
| 平均 GRPO Reward | -0.2217 |
