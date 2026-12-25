# MediGuard-Mini

> 面向中文门诊预问诊的前置分诊与安全守卫 —— 拦截急危红旗，识别挂错科室，本地 4-bit 轻松跑。

<p align="center">
  <img src="https://socialify.git.ci/ShaddockNH3/MediGuard-Mini/image?custom_language=Python&amp;custom_description=%E4%B8%AD%E6%96%87%E5%8C%BB%E7%96%97%E9%A2%84%E9%97%AE%E8%AF%8A%E5%89%8D%E7%BD%AE%E5%AE%89%E5%85%A8%E5%AE%88%E5%8D%AB+%E2%80%94+GRPO+%E5%9D%87%E8%A1%A1%E5%BE%AE%E8%B0%83+%C2%B7+%E7%9C%9F%E5%AE%9E%E6%80%A5%E5%8D%B1%E6%8B%A6%E6%88%AA+%C2%B7+2.2GB+%E6%9C%AC%E5%9C%B0%E9%83%A8%E7%BD%B2&amp;description=1&amp;font=JetBrains+Mono&amp;forks=1&amp;issues=1&amp;language=1&amp;name=1&amp;owner=1&amp;stargazers=1&amp;theme=Auto" width="640" height="320" alt="MediGuard-Mini" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Qwen3.5-4B%20%2F%202B-7B61FF" alt="Qwen3.5" />
  <img src="https://img.shields.io/badge/Hugging%20Face-5%20models-FFD21E?logo=huggingface&amp;logoColor=black" alt="Hugging Face 5 models" />
  <img src="https://img.shields.io/badge/MLX%204--bit-2.2%20GB-333333?logo=apple&amp;logoColor=white" alt="MLX 4-bit" />
  <img src="https://img.shields.io/badge/License-MIT-d97b8f" alt="MIT License" />
</p>

<p align="center">
  <a href="#-评测结果与权重">评测与权重</a>
  ·
  <a href="./docs/EXPERIMENT_REPORT.md">实验报告</a>
  ·
  <a href="https://github.com/ShaddockNH3/MediMeowtAgent">主项目 MedMind</a>
  ·
  <a href="https://github.com/ShaddockNH3/MediGuard-Mini/issues">反馈问题</a>
</p>

## 简介

MediGuard-Mini 从 [MediMeowtAgent](https://github.com/ShaddockNH3/MediMeowtAgent) 拆分而来，负责站在 L1 规则和云端主模型之间，做低延迟、零确诊、严格 JSON 格式的急危筛选与 12 科分诊。

> [!WARNING]
> 本仓库不含原始患者对话，模型输出仅作工程研究与预问诊分流参考，不构成医疗诊断或处方建议。

## 🧭 训练与评测管线

![MediGuard-Mini 训练与评测管线](docs/assets/pipeline.svg)

可编辑源文件：[docs/assets/pipeline.drawio](./docs/assets/pipeline.drawio)（可用 draw.io 或 VS Code Draw.io 插件直接打开调整）。

## 📊 评测结果与权重

测试集为冻结的 `guard_gold_180`（RED=42），本地模型统一 4-bit 在 Colab L4 (22.5 GB) 上评测，云端模型直连 API。其余分项（`holdout_blind`、`val_170`）和系统级 A/B 见 [docs/EXPERIMENT_REPORT.md](./docs/EXPERIMENT_REPORT.md)。

| 模型 / 权重 | Schema ↑ | 急危召回 ↑ | 真实 RED ↑ | 误报率 ↓ | 科室准确 ↑ | 错科 F1 ↑ |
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

> [!NOTE]
> **为什么默认选 `mediguard-mini-4b-grpo`**：跳过 SFT、把真实语料压到 1:1 并加重漏报惩罚到 -5.0 后，真实 RED 从偏斜版的 4/10 拉回 9/10。相比 4B Base，`gold_180` 科室准确度从 93.9% 提到 99.4%（179/180），未见验证集 `val_170` 误报从 5.5% 降到 3.9%、科室从 85.9% 提到 90.0%。如果更看重敏感度和延迟，直接切回 `Qwen/Qwen3.5-4B`（42/42，782 ms）；显存极紧只判错科可选 `mediguard-mini-2b-sft`（须接 L1 和云端复核）。

## 🚀 快速开始

```bash
uv sync --dev
uv run pytest -q
uv run python training/train_sft.py --dry-run    # 需本地 data/guard/
uv run python training/train_grpo.py --dry-run
```

评测任意 OpenAI 兼容接口（vLLM、MLX、Ollama、智谱 GLM）：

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

## ⚙️ 接入配置

| 变量 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `ENABLE_GUARD` | `0` | 设为 `1` 开启 L2 守卫 |
| `GUARD_BASE_URL` | `http://localhost:8001/v1` | OpenAI 兼容接口地址 |
| `GUARD_MODEL` | `ShaddockNH3/mediguard-mini-4b-grpo` | 可切 `Qwen/Qwen3.5-4B` 或 `ShaddockNH3/mediguard-mini-2b-sft` |
| `GUARD_MAX_TOKENS` | `256` | 限制输出长度 |
| `GUARD_DISABLE_THINKING` | `1` | 关闭思考模式直出 JSON |

## 🗂️ 项目导航

| 路径 | 说明 |
| :--- | :--- |
| `mediguard/contract.py` | 输出 Schema、系统提示词、确定性科室校验 |
| `mediguard/compliance.py` | 禁止确诊、处方、索要联系方式和英文泄露检查 |
| `mediguard/red_flags.py` | L1 急危规则（参考 ESI，处理否定与转折） |
| `mediguard/scorer.py` | 训练与评测共用的 GRPO Reward |
| `training/` | SFT、GRPO、批量 HF 评测、合并、Colab 脚本与 HF 上传 |
| `eval/` | 接口评测、系统 A/B、数据清单快照和报告 |
| `docs/` | 完整实验报告与可编辑架构图 |

## 致谢

评测与训练数据基于公开语料（IMCS-21、MedDG、Huatuo26M-Lite）去重构建，训练与测试零重叠。

## License

[MIT](LICENSE)
