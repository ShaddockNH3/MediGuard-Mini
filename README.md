# MediGuard-Mini

面向中文门诊预问诊的轻量前置分诊与安全守卫工具包，放在 L1 硬规则和云端主模型之间，负责识别急危红旗和挂错科室。

```text
患者输入 -> 隐私脱敏 -> L1 规则 (0ms) -> L2 MediGuard (4B/2B) -> L3 主模型
```

## 实测对比

全部模型均在冻结考卷 `guard_gold_180`（RED=42）上统一评测，本地模型为 4-bit 量化（Colab NVIDIA L4 22.5 GB，PyTorch 2.14.1 / transformers 5.27.1 / trl 1.20.0），云端 GLM 为直连 API（0 报错）。完整分项（`holdout_blind`、`val_170`）、系统级 A/B 与错例复盘见 [docs/EXPERIMENT_REPORT.md](docs/EXPERIMENT_REPORT.md)。

| 模型 | Schema ↑ | 急危召回 ↑ | 真实 RED ↑ | 误报率 ↓ | 科室准确 ↑ | 错科 F1 ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| glm-4v-flash (API) | **100.0%** | 81.0% (34/42) | 2/10 | **0.0%** | 91.7% | 83.7% |
| glm-4-flash (API) | **100.0%** | 71.4% (30/42) | 3/10 | **0.0%** | 90.0% | 95.0% |
| Qwen3.5-4B Base | **100.0%** | **100.0%** (42/42) | **10/10** | **0.0%** | 93.9% | **100.0%** |
| Qwen3.5-4B Base + 均衡 GRPO | **100.0%** | 97.6% (41/42) | 9/10 | **0.0%** | **99.4%** | **100.0%** |
| Qwen3.5-4B SFT | **100.0%** | 92.9% (39/42) | 7/10 | **0.0%** | 97.2% | 94.7% |
| Qwen3.5-4B SFT + GRPO | **100.0%** | 85.7% (36/42) | 4/10 | **0.0%** | 96.1% | 97.4% |
| Qwen3.5-2B Base | 81.7% | 85.7% (36/42) | 7/10 | 33.9% | 63.9% | 35.6% |
| Qwen3.5-2B SFT | **100.0%** | 81.0% (34/42) | 3/10 | 0.8% | 93.9% | 94.7% |
| Qwen3.5-2B SFT + GRPO | **100.0%** | 78.6% (33/42) | 2/10 | 1.5% | 92.8% | 92.3% |

*说明：已探测 `glm-4.7-flash`（429 访问量过大）与 `glm-4.7`（429 余额不足），暂无法完成评测。P50 延迟（4-bit）：4B Base `782 ms`、4B 均衡 GRPO `1298 ms`、2B SFT `527 ms`、glm-4v-flash `1634 ms`。*

主要结论：

- **默认推荐（自研最佳微调版）**：`ShaddockNH3/mediguard-mini-4b`（跳过 SFT、直接从 4B Base 用「真实 1:1 均衡池 + -5.0 漏报惩罚」跑 GRPO），真实 RED 召回从偏斜版的 4/10 拉回 **9/10（41/42）**，同时保持 0.0% 误报、**99.4% 科室准确度（179/180）** 和 100.0% 错科 F1。
- **官方基座对照**：零微调 `Qwen/Qwen3.5-4B` Base 做到 42/42 急危召回、0.0% 误报和 782 ms 延迟（比挂 LoRA 快约 38%），可随时作为零训练备选切换。
- **轻量备选**：`ShaddockNH3/mediguard-mini-2b`（Qwen3.5-2B SFT，4-bit 约 1.5 GB，527 ms）适合做错科识别和 JSON 校验，但真实急危召回仅 3/10，必须配合 L1 和云端 L3，不能单独拦截急诊。

## 快速开始

```bash
uv sync --dev
uv run pytest -q
uv run python training/train_sft.py --dry-run    # 需本地 data/guard/
uv run python training/train_grpo.py --dry-run
```

用 OpenAI 兼容接口跑基准测试（vLLM、Ollama、智谱 GLM 通用）：

```bash
uv run python eval/run_benchmark.py \
  --gold data/guard/guard_gold_180.jsonl \
  --base-url https://open.bigmodel.cn/api/paas/v4 \
  --model glm-4v-flash \
  --api-key "$ZHIPU_API_KEY"
```

离线对比 L1 规则和 L1 + 守卫：

```bash
uv run python eval/run_system_ab.py \
  --gold data/guard/guard_gold_180.jsonl \
  --guard-preds <preds.jsonl> \
  --out-json system_ab.json
```

## 目录结构

| 路径 | 说明 |
| :--- | :--- |
| `mediguard/contract.py` | 输出 Schema、系统提示词和确定性科室校验 |
| `mediguard/compliance.py` | 零确诊、零处方、零索要联系方式、零英文泄露检查 |
| `mediguard/red_flags.py` | L1 急危规则引擎（参考 ESI，支持否定与转折） |
| `mediguard/scorer.py` | 训练与评测共用的 GRPO Reward（漏报 RED 净 -2.5） |
| `training/` | SFT、GRPO、批量 HF 评测、权重合并、Colab 脚本与上传工具 |
| `eval/` | 接口评测脚本、系统 A/B、数据集快照与 JSON 报告 |

## 服务配置

配合 [MediMeowtAgent](https://github.com/ShaddockNH3/MediMeowtAgent) 使用时常用环境变量：

| 变量 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `ENABLE_GUARD` | `0` | 设为 `1` 开启 L2 前置守卫 |
| `GUARD_BASE_URL` | `http://localhost:8001/v1` | OpenAI 兼容接口地址 |
| `GUARD_MODEL` | `ShaddockNH3/mediguard-mini-4b` | 默认自研均衡 GRPO 权重（备选 `Qwen/Qwen3.5-4B`） |
| `GUARD_MAX_TOKENS` | `256` | 限制输出长度和尾延迟 |
| `GUARD_DISABLE_THINKING` | `1` | 关闭思考模式直出 JSON |

## 限制说明

- 本仓库不包含原始患者对话与模型权重，仅供工程研究和预问诊分流参考，不构成医疗诊断或处方建议。
- 评测与训练数据基于公开语料（IMCS-21、MedDG、Huatuo26M-Lite）去重构建，训练与测试零重叠。

## License

[MIT](LICENSE)
