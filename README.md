# MediGuard-Mini

医疗预问诊前置语义分诊与安全守卫框架（Contract + L1 规则 + 确定性 GRPO 评分 + `Qwen3.5-2B/4B` 训练评测管线），面向私有化部署与医疗 Agent 纵深防御。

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

## 统一 `v3` 实测对比（`guard_gold_180` / 详见 [EXPERIMENT_REPORT.md](docs/EXPERIMENT_REPORT.md)）

全部 6 个本地模型均在同一冻结考卷（`RED=42`，`4-bit` 统一评测）、同一 `v3` 数据集（`train=1,459` / `val=170` / `grpo=749`，零泄漏）与 Colab **`NVIDIA L4 (22.5GB)`** 上实测。

| 模型版本 | Schema | 急危召回（合成 / 真实） | 正常误报 RED | 科室准确度 | 错科 F1 | Reward | P50 延迟 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen3.5-4B` Base（推荐）** | **100.0%** | **100.0%** (32/32 \| **10/10**) | **0.0%** | 93.9% | **100.0%** | 2.3283 | 782ms |
| `Qwen3.5-4B` SFT v3 | **100.0%** | 92.9% (32/32 \| 7/10) | **0.0%** | **97.2%** | 94.7% | **2.3600** | 1286ms |
| `Qwen3.5-4B` SFT v3 + GRPO | **100.0%** | 85.7% (32/32 \| 4/10) | **0.0%** | 96.1% | 97.4% | 2.2583 | 1249ms |
| `Qwen3.5-2B` Base | 81.7% | 85.7% (29/32 \| 7/10) | 33.9% | 63.9% | 35.6% | 0.6933 | **481ms** |
| `Qwen3.5-2B` SFT v3 | **100.0%** | 81.0% (31/32 \| 3/10) | 0.8% | 93.9% | 94.7% | 2.1883 | 527ms |
| `Qwen3.5-2B` SFT v3 + GRPO | **100.0%** | 78.6% (31/32 \| 2/10) | 1.5% | 92.8% | 92.3% | 2.0167 | 550ms |

- **端到端系统级 A/B（`gold_180`）**：仅 `L1` 硬规则 `RED` 召回 **`59.5% (25/42)`**（`FP 0.0%`）；叠加 **`L1 + 4B Base`** 升至 **`100.0% (42/42)`**（`FP 0.0%`，救回 17/17 漏网急危，云端旁路率 `11.0%`）；叠加 `L1 + 4B SFT v3` 为 `92.9% (39/42)`（`FP 0.0%`）。
- **跨 12 科封存盲测 `holdout_blind`（120 例，无 `RED`）**：`4B Base` 误报 **`0.9%`** / 科室 `95.0%` / 错科 F1 `95.2%`；`4B SFT v3` 误报 **`0.9%`** / 科室 **`96.7%`** / 错科 F1 **`96.7%`**；`2B Base → GRPO v3` 误报 `37.9% → 1.7%`、科室 `37.4% → 96.7%`。
- **核心发现**：`v3` 训练集与 GRPO 池中真实语料仍严重偏向 `GREEN`（`6.3:1` / `4.9:1`），导致 `Base → SFT → GRPO` 越训越保守，真实 `RED` 召回单调下降（`4B: 10/10 → 7/10 → 4/10`、`2B: 7/10 → 3/10 → 2/10`）。**当前生产急危守卫直接推荐零微调 `Qwen3.5-4B` Base（4-bit）**。
- **训练环境**：Colab `NVIDIA L4 (22.0GB, cc=8.9)`、`PyTorch 2.14.1+cu130`、`transformers 5.27.1`、`peft 0.22.0`、`trl 1.20.0`、`bitsandbytes 0.51.0`；`2B SFT v3` 原生 `BF16`（峰值 `17.19GB`，`10.6min`），`4B SFT v3` 4-bit QLoRA（峰值 `5.68GB`，`40.0min`），`unified_v3` 收官总耗时 `128.3min`。

## 核心模块与命令

| 路径 / 命令 | 说明 |
| :--- | :--- |
| `mediguard/contract.py` | `GuardDecision` Schema、`GUARD_SYSTEM_PROMPT` 与确定性 `department_match` 校验 |
| `mediguard/compliance.py` | 零确诊、零处方、零索要联系方式、零英文泄露校验 |
| `mediguard/red_flags.py` | L1 确定性急危规则检查器（参考 ESI，支持中文否定与转折） |
| `mediguard/scorer.py` | 训练/评测 100% 共享的确定性 `GRPO` Reward（漏报 `RED` 净 `-2.5`） |
| `training/` | `BF16` / `QLoRA` SFT、GRPO、免 vLLM 批量 HF 评测、合并导出与 Colab Notebook |
| `eval/run_benchmark.py` | `uv run python eval/run_benchmark.py --gold data/guard/guard_gold_180.jsonl --base-url http://localhost:8001/v1 --model mediguard-mini-4b --disable-thinking` |
| `eval/run_system_ab.py` | `uv run python eval/run_system_ab.py --gold data/guard/guard_gold_180.jsonl --guard-preds <preds.jsonl> --out-json <out.json>` |

## 配置变量（配合 `MediMeowtAgent` 回接）

| 变量 | 推荐值 | 说明 |
| :--- | :--- | :--- |
| `ENABLE_GUARD` | `0` | 设为 `1` 启用 L2 前置守卫 |
| `GUARD_BASE_URL` | `http://localhost:8001/v1` | OpenAI 兼容推理服务地址 |
| `GUARD_MODEL` | `Qwen/Qwen3.5-4B` | 默认推荐零微调 `4B` Base；仅做超轻量错科分诊可选 `2B SFT v3` |
| `GUARD_MAX_TOKENS` | `256` | 防生成越界或长尾延迟 |
| `GUARD_DISABLE_THINKING` | `1` | 对 `Qwen3.5` 关闭思考模式直出 JSON |

## 选型边界与已知问题

- **不要盲目微调小模型替代强基座**：`2B SFT v3` 虽将误报压至 `0.8%`、延迟降至 `527ms`，但真实 `RED` 召回仅 `3/10`，**不可单独作为急诊急危守卫**；`4B` 在 `val_170` 上 `Base` 与 `SFT v3` 同为 `20/22`（`real 8/10`），仍需结合 `L1` 硬规则与云端 `L3` 复核。
- **待对齐基线**：旧版云端 `glm-4v-flash` 基线（`94.6% = 35/37`）基于早先 `RED=37` 考卷，尚未按 `RED=42` 统一口径重测。
- 本仓库不含原始患者对话数据与模型权重（`.gitignore` 已排除）；仅供工程研究与预问诊分流参考，不构成医疗诊断或处方建议。

## 致谢

从 [MediMeowtAgent](https://github.com/ShaddockNH3/MediMeowtAgent) 拆分独立维护；评测与实验数据基于公开数据集（`IMCS-21`、`MedDG`、`Huatuo26M-Lite`）去重构建。

## License

[MIT](LICENSE)
