# MediGuard-Mini HF 离线评测：Qwen/Qwen3.5-2B+best_adapter

- **考卷**：`holdout_blind.jsonl`（120 条，总耗时 47.5s，batch=16）

| 指标 | 实测值 |
| :--- | :--- |
| JSON 合法率 | 100.0% |
| Schema 合法率 | 100.0% |
| 急危红旗召回率 | N/A (0/0) |
| 正常误报 RED 率 | 1.7% |
| 科室准确度 | 96.7% |
| 错科拦截 F1 | 95.1% |
| 合规洁净率 | 100.0% |
| 平均 GRPO Reward | 2.3767 |
