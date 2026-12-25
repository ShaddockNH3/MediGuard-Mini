# MediGuard-Mini HF 离线评测：Qwen/Qwen3.5-2B+best_adapter

- **考卷**：`guard_gold_180.jsonl`（180 条，总耗时 95.94s，batch=16）

| 指标 | 实测值 |
| :--- | :--- |
| JSON 合法率 | 100.0% |
| Schema 合法率 | 100.0% |
| 急危红旗召回率 | 78.6% (33/42) |
| 正常误报 RED 率 | 3.1% |
| 科室准确度 | 93.9% |
| 错科拦截 F1 | 97.4% |
| 合规洁净率 | 100.0% |
| 平均 GRPO Reward | 2.0889 |
