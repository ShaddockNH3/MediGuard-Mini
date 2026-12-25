# MediGuard-Mini

医疗预问诊前置语义分诊与安全守卫小模型（Contract + L1 规则 + 确定性 GRPO 评分 + `Qwen3.5-2B/4B` 训练评测管线），面向私有化部署与医疗 Agent 纵深防御。

```text
患者输入 -> 隐私脱敏 -> L1 硬规则(0ms) -> L2 MediGuard-Mini(命中RED旁路/非RED仅传错科提示) -> L3 云端主模型(urgency_check 复核 + SOAP)
```

## 快速开始

```bash
uv sync --dev
uv run pytest -q
uv run python training/train_sft.py --dry-run    # 需准备本地 data/guard/
uv run python training/train_grpo.py --dry-run
```

## 核心模块

| 路径 | 说明 |
| :--- | :--- |
| `mediguard/contract.py` | `GuardDecision` Schema、`GUARD_SYSTEM_PROMPT`、别名归一化与确定性 `department_match` 校验 |
| `mediguard/compliance.py` | 零确诊、零处方、零索要联系方式、零英文泄露校验 |
| `mediguard/red_flags.py` | L1 确定性急危规则检查器（参考 ESI，支持中文否定与转折） |
| `mediguard/scorer.py` | 训练/评测 100% 共享的确定性 `GRPO` Reward（漏报 `RED` 净 `-2.5`，禁加科室分） |
| `training/` | 原生 `BF16` / `QLoRA` SFT、GRPO、免 vLLM 批量 HF 评测、LoRA 合并与 Colab 自动断卡 Notebook |
| `eval/` | OpenAI 兼容端点统一评测、系统级 `L1 vs L1+Guard` A/B、零泄漏清单快照与报告 |

## 实测消融（`guard_gold_180` / 详见 [EXPERIMENT_REPORT.md](docs/EXPERIMENT_REPORT.md)）

| 方案 | JSON/Schema | 急危召回 | 正常误报 RED | 错科拦截 F1 | 合规洁净 | 平均 Reward |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 云端 `glm-4v-flash` 基线 v2 | 98.9% | 94.6% (35/37) | 2.2% | 85.7% | 100.0% | 2.0222 |
| `Qwen3.5-4B` Base（4-bit） | 100.0% | **97.3% (36/37)** | 3.7% | 90.0% | 100.0% | **2.2517** |
| `Qwen3.5-2B` Base（4-bit） | 80.0% | 81.0% (34/42) | 32.3% | 34.3% | 100.0% | 0.6767 |
| `Qwen3.5-2B` BF16 SFT v2 | 100.0% | 78.6% (33/42) | 3.1% | 97.4% | 100.0% | 2.0889 |
| `Qwen3.5-2B` SFT v2 + GRPO | **100.0%** | 76.2% (32/42) | **0.8%** | **100.0%** | **100.0%** | 2.0961 |

> 跨 12 科封存盲测 `holdout_blind`（120 例）：`2B Base → GRPO v2` 误报 `44.8% → 0.9%`、科室准确度 `35.2% → 97.5%`、错科 F1 `43.5% → 96.7%`、Reward `-0.2217 → 2.3958`。

## 评测命令

| 场景 | 命令 |
| :--- | :--- |
| 离线评分自检 | `uv run python -m mediguard.scorer --gold data/guard/guard_gold_180.jsonl --self-check` |
| 兼容端点评测 | `uv run python eval/run_benchmark.py --gold data/guard/guard_gold_180.jsonl --base-url http://localhost:8001/v1 --model mediguard-mini-2b --disable-thinking` |
| 系统级 A/B | `uv run python eval/run_system_ab.py --gold data/guard/guard_gold_180.jsonl --guard-preds <preds.jsonl>` |

## 配置变量（配合 `MediMeowtAgent` 回接）

| 变量 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `ENABLE_GUARD` | `0` | 设为 `1` 启用 L2 前置守卫 |
| `GUARD_BASE_URL` | `http://localhost:8001/v1` | OpenAI 兼容推理服务地址 |
| `GUARD_MODEL` | `mediguard-mini-2b` | 服务模型名（配合 L1+L3 使用；单模型急诊兜底可选 `Qwen3.5-4B` Base） |
| `GUARD_MAX_TOKENS` | `256` | 防生成越界或长尾延迟 |
| `GUARD_DISABLE_THINKING` | `1` | 对 `Qwen3.5` 关闭思考模式直出 JSON |

## 已知问题与安全边界

- **`2B SFT v2 + GRPO` 不可单独作为唯一急诊急危守卫**：受真实语料 `GREEN:RED` 高偏斜与 SFT 后策略熵塌缩（`0.029`、`frac_reward_zero_std=0.825`）影响，真实口语 `RED` 召回停在 `76.2% (32/42)`；生产需配合 L1 硬规则 + `4B Base` 或云端 L3 纵深防御。
- 本仓库不含原始患者对话数据与模型权重（已由 `.gitignore` 排除）；仅供工程研究与预问诊分流参考，不构成医疗诊断或处方建议。

## 致谢

从 [MediMeowtAgent](https://github.com/ShaddockNH3/MediMeowtAgent) 拆分独立维护；评测与实验数据基于公开数据集（`IMCS-21`、`MedDG`、`Huatuo26M-Lite`）去重构建。

## License

[MIT](LICENSE)
