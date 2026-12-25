# MediGuard-Mini HF 离线评测：/content/drive/MyDrive/mediguard-2B-v3/runs/Qwen__Qwen3.5-2B/sft_v2_merged+best_adapter

- **考卷**：`guard_gold_180.jsonl`（180 条，总耗时 81.36s，batch=16）

| 指标 | 实测值 |
| :--- | :--- |
| JSON 合法率 | 100.0% |
| Schema 合法率 | 100.0% |
| 急危红旗召回率 | 76.2% (32/42) |
| 正常误报 RED 率 | 0.8% |
| 科室准确度 | 93.9% |
| 错科拦截 F1 | 100.0% |
| 合规洁净率 | 100.0% |
| 平均 GRPO Reward | 2.0961 |
