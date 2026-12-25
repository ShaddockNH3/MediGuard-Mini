# MediGuard-Mini

面向中文门诊预问诊的前置分诊与安全守卫，放在 L1 规则和云端主模型之间，用来拦急危红旗和挂错科室。

```text
患者输入 -> 隐私脱敏 -> L1 规则 (0ms) -> L2 MediGuard (4B/2B) -> L3 主模型
```

## 评测结果

测试集为冻结的 `guard_gold_180`（RED=42），本地模型统一 4-bit 在 Colab L4 (22.5 GB) 上评测，云端模型直连 API。其余分项（`holdout_blind`、`val_170`）和系统级 A/B 见 [docs/EXPERIMENT_REPORT.md](docs/EXPERIMENT_REPORT.md)。

| 模型 | Schema ↑ | 急危召回 ↑ | 真实 RED ↑ | 误报率 ↓ | 科室准确 ↑ | 错科 F1 ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| glm-4v-flash | 100.0% | 81.0% (34/42) | 2/10 | 0.0% | 91.7% | 83.7% |
| glm-4-flash | 100.0% | 71.4% (30/42) | 3/10 | 0.0% | 90.0% | 95.0% |
| [Qwen3.5-4B Base](https://huggingface.co/Qwen/Qwen3.5-4B) | 100.0% | **100.0%** (42/42) | **10/10** | **0.0%** | 93.9% | **100.0%** |
| [4B Base + 均衡 GRPO](https://huggingface.co/ShaddockNH3/mediguard-mini-4b-grpo) | **100.0%** | 97.6% (41/42) | 9/10 | **0.0%** | **99.4%** | **100.0%** |
| [4B SFT](https://huggingface.co/ShaddockNH3/mediguard-mini-4b-sft) | 100.0% | 92.9% (39/42) | 7/10 | 0.0% | 97.2% | 94.7% |
| [4B SFT + GRPO (LoRA)](https://huggingface.co/ShaddockNH3/mediguard-mini-4b-sft-grpo-lora) | 100.0% | 85.7% (36/42) | 4/10 | 0.0% | 96.1% | 97.4% |
| [Qwen3.5-2B Base](https://huggingface.co/Qwen/Qwen3.5-2B) | 81.7% | 85.7% (36/42) | 7/10 | 33.9% | 63.9% | 35.6% |
| [2B SFT](https://huggingface.co/ShaddockNH3/mediguard-mini-2b-sft) | 100.0% | 81.0% (34/42) | 3/10 | 0.8% | 93.9% | 94.7% |
| [2B SFT + GRPO (LoRA)](https://huggingface.co/ShaddockNH3/mediguard-mini-2b-sft-grpo-lora) | 100.0% | 78.6% (33/42) | 2/10 | 1.5% | 92.8% | 92.3% |

为什么默认选 `ShaddockNH3/mediguard-mini-4b-grpo`（Qwen3.5-4B Base + 均衡 GRPO）：

- 跳过 SFT 直接从 4B Base 跑 GRPO，把真实语料里普通和急危压到 1:1 并将漏报惩罚加重到 -5.0，真实 RED 从偏斜版的 4/10 拉回 9/10。
- 对比 4B Base，它在 `guard_gold_180` 上科室准确度从 93.9% 提到 99.4%（179/180），综合 Reward 更高（2.3456 vs 2.3283）；在未见验证集 `val_170` 上误报从 5.5% 降到 3.9%，科室准确度从 85.9% 提到 90.0%。
- 代价是 `guard_gold_180` 上少抓 1 条急危（41/42），且推理慢一些（1298 ms vs 782 ms）。如果你更看重急危敏感度和速度，直接切回 `Qwen/Qwen3.5-4B` 就行。
- 显存很紧、只用来判错科和吐 JSON，可以选用 `ShaddockNH3/mediguard-mini-2b-sft`（4-bit 约 1.5 GB，527 ms），但它真实急危只抓到 3/10，必须接 L1 规则和云端复核。

## 快速开始

```bash
uv sync --dev
uv run pytest -q
uv run python training/train_sft.py --dry-run    # 需本地 data/guard/
uv run python training/train_grpo.py --dry-run
```

评测任意 OpenAI 兼容接口（vLLM、Ollama、智谱 GLM）：

```bash
uv run python eval/run_benchmark.py \
  --gold data/guard/guard_gold_180.jsonl \
  --base-url https://open.bigmodel.cn/api/paas/v4 \
  --model glm-4v-flash \
  --api-key "$ZHIPU_API_KEY"
```

离线对比 L1 规则与 L1 + 守卫：

```bash
uv run python eval/run_system_ab.py \
  --gold data/guard/guard_gold_180.jsonl \
  --guard-preds <preds.jsonl> \
  --out-json system_ab.json
```

## 目录

| 路径 | 说明 |
| :--- | :--- |
| `mediguard/contract.py` | 输出 Schema、系统提示词、确定性科室校验 |
| `mediguard/compliance.py` | 禁止确诊、处方、索要联系方式和英文泄露的检查 |
| `mediguard/red_flags.py` | L1 急危规则（参考 ESI，处理否定与转折） |
| `mediguard/scorer.py` | 训练与评测共用的 GRPO Reward |
| `training/` | SFT、GRPO、批量 HF 评测、合并、Colab 脚本、HF 上传 |
| `eval/` | 接口评测、系统 A/B、数据清单快照和报告 |

## 常用变量

配合 [MediMeowtAgent](https://github.com/ShaddockNH3/MediMeowtAgent) 使用时：

| 变量 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `ENABLE_GUARD` | `0` | 设为 `1` 开启 L2 守卫 |
| `GUARD_BASE_URL` | `http://localhost:8001/v1` | OpenAI 兼容接口地址 |
| `GUARD_MODEL` | `ShaddockNH3/mediguard-mini-4b-grpo` | 可切换 `Qwen/Qwen3.5-4B` 或 `ShaddockNH3/mediguard-mini-2b-sft` |
| `GUARD_MAX_TOKENS` | `256` | 限制输出长度 |
| `GUARD_DISABLE_THINKING` | `1` | 关闭思考模式直出 JSON |

## 说明

- 仓库不含原始患者对话和模型权重，结果仅作工程与分流参考，不构成医疗建议。
- 数据来自公开语料（IMCS-21、MedDG、Huatuo26M-Lite）去重构建，训练与测试零重叠。

## License

[MIT](LICENSE)
