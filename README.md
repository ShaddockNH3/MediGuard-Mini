# MediGuard-Mini

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./docs/assets/banner-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="./docs/assets/banner-light.svg" />
    <img src="./docs/assets/banner-light.svg" width="640" alt="MediGuard-Mini" />
  </picture>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-%3E%3D3.11-3776AB?logo=python&amp;logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/Qwen3.5-4B%20%2F%202B-615CED" alt="Qwen3.5" />
  <a href="https://huggingface.co/ShaddockNH3"><img src="https://img.shields.io/badge/Hugging%20Face-5%20models-FFD21E?logo=huggingface&amp;logoColor=black" alt="Hugging Face 5 models" /></a>
  <img src="https://img.shields.io/badge/MLX-4--bit-333333?logo=apple&amp;logoColor=white" alt="MLX 4-bit" />
  <a href="./LICENSE"><img src="https://img.shields.io/badge/License-MIT-d97b8f" alt="MIT License" /></a>
</p>

<p align="center">
  <a href="#-快速开始与部署">快速开始</a>
  ·
  <a href="#-评测结果与权重">评测与权重</a>
  ·
  <a href="./docs/EXPERIMENT_REPORT.md">实验报告</a>
  ·
  <a href="https://github.com/ShaddockNH3/MediMeowtAgent">主项目 MedMind</a>
  ·
  <a href="https://github.com/ShaddockNH3/MediGuard-Mini/issues">反馈问题</a>
</p>

MediGuard-Mini 从 [MediMeowtAgent（MedMind）](https://github.com/ShaddockNH3/MediMeowtAgent) 拆分而来，是面向普通门诊预问诊系统的轻量级 L2 前置分诊守卫模型仓库，负责在 0ms 硬规则与云端主模型之间执行低延迟、零确诊、严格 JSON 契约的急危筛选与 12 科分流。

> [!WARNING]
> 本仓库不含原始患者对话数据，模型输出仅作工程研究与预问诊分流参考，不构成医疗诊断或处方建议。

## 目录

- [简介](#-简介)
- [训练与评测管线](#-训练与评测管线)
- [核心发现与机制复盘](#-核心发现与机制复盘)
- [评测结果与权重](#-评测结果与权重)
- [快速开始与部署](#-快速开始与部署)
- [接入配置](#-接入配置)
- [项目目录结构](#-项目目录结构)
- [已知限制](#-已知限制)
- [致谢](#-致谢)
- [License](#-license)

## 📖 简介

在真实门诊预问诊链路中，纯正则硬规则容易漏掉口语化危急表述（例如“剧烈咳嗽好像快要窒息”“黑便看着像血”），而每条消息都直连高成本云端大模型又会拉高延迟与误判风险。`MediGuard-Mini` 专注于 **三层纵深防御架构中的 L2 语义守卫层**：

```text
患者输入 → 隐私脱敏 → L1 硬规则（0ms，命中 RED 立即急诊）
  → L2 MediGuard-Mini（命中 RED 短路旁路；非 RED 仅透传错科提示）
  → L3 云端主模型 API（语义复核 + 多轮追问 / SOAP 生成）
```

四条硬性契约约束：

- **严格 JSON Schema**：直出符合 `mediguard/contract.py` 的结构化分诊决策，禁用冗余思考模式（`enable_thinking: false`）。
- **零确诊与零处方**：`mediguard/compliance.py` 强制拦截隐性诊断、处方剂量、索要联系方式与英文长句泄露。
- **不对称风险惩罚**：急危漏报（`missed_red`）惩罚远高于正常误报，且严禁靠科室匹配分抵消漏报惩罚。
- **训练与测试零重叠**：两套冻结盲测考卷（`guard_gold_180`、`holdout_blind`）按 SHA-256 锁定，严禁进入 SFT 或 GRPO 数据池。

## 🧭 训练与评测管线

![MediGuard-Mini 训练与评测管线](docs/assets/pipeline.svg)

完整训练与评估闭环分为 5 步：

1. **多源分组去重**：整合 Huatuo26M-Lite、MedDG、IMCS-21 与对抗边界样本，执行模板组隔离与文本指纹交叉校验（`overlap == 0`）。
2. **统一 Contract 与提示词**：训练、验证、盲测与线上推理共享同一套 `contract.py` 系统提示词与科室校验逻辑。
3. **SFT 与均衡 GRPO 对照**：在 `Qwen3.5-2B / 4B` 上统一完成 4-bit / BF16 对照实验，验证真实语料配比与漏报惩罚系数对召回率的影响。
4. **Colab L4 批量消融**：统一通过 `training/eval_hf.py --load-in-4bit` 在 `guard_gold_180`、`holdout_blind`（120 例）与 `val_170` 上横向评测。
5. **Apple Silicon MLX 实机验收**：在宿主机以 4.503-bit MLX 量化拉起本地 OpenAI 兼容服务（`:8001`），执行端到端 `L1 + L2` 系统级 A/B 消融。

训练与评测共用的 **GRPO Reward（`mediguard/scorer.py`）**：

| 判定项 | 得分 / 惩罚 | 设计目的 |
| :--- | :---: | :--- |
| 合法 JSON 且通过 Pydantic Schema | `+0.5` | 保证网关零解析崩溃 |
| 分诊级别一致 | `+1.0` | 对齐三档急缓标准（`YELLOW/GREEN` 轻差 `-0.2`） |
| 急危漏报（`gold=RED, pred!=RED`） | **`-3.0`（均衡版 `-5.0`）** | 严防真实急危滑坡，且**禁加科室匹配分** |
| 正常误报 `RED` | `-1.0` | 控制过度报警与急诊分流噪音 |
| 错科判定与推荐科室一致 | `+1.0` / `-0.5` | 强化 12 科分诊准确度 |
| 合规越界 / 英文泄露 | `-2.0` | 零容忍确诊、处方与索要隐私 |

## ✨ 核心发现与机制复盘

1. **真实语料内部 `6.3 : 1` 失衡会导致“越训越保守”**：尽管总池比例表面均衡，但原始真实对话腔里 `GREEN : RED` 高达 `6.3 : 1`（`train.jsonl` 中 `real GREEN=910` vs `real RED=144`）。结果模型学到“真实口语 ≈ GREEN”的捷径，导致 `4B Base → SFT → GRPO` 真实 `RED` 召回单调滑坡（`10/10 → 7/10 → 4/10`）。
2. **`1 : 1` 均衡 GRPO + `-5.0` 漏报惩罚成功逆转滑坡**：跳过 SFT、直接从 `4B Base` 启动均衡 GRPO（`real GREEN:RED ≈ 1.06:1`，漏报净罚 `-5.0`），将 `gold_180` 真实 `RED` 从 `4/10` 拉回 **`9/10`（总体 `41/42 = 97.6%`）**，且保持 **`0.0%` 误报、`99.4%` 科室准确度（`179/180`）、`100.0%` 错科 F1**。
3. **强基座 + 好契约表现同样出色**：零微调 `Qwen3.5-4B Base`（4-bit）在 `gold_180` 达成 `42/42` 召回与 `0.0%` 误报，且推理 P50 比挂载 LoRA 的 SFT/GRPO 快约 38%（`782 ms` vs `1,286 ms`）。
4. **本地 Apple Silicon 4-bit MLX 真机验证通过**：在主项目 `MediMeowtAgent` 端到端实测中，`mediguard-mini-4b-grpo`（4-bit MLX）将 `L1` 的 `59.5%` 急危召回拉满至 **`100.0% (42/42)`**，并真实拦截了一例云端未升级的慢支肺气肿窒息风险病例（`ht_18001453`）。

## 📊 评测结果与权重

### 主表：`guard_gold_180`（冻结测试集，RED=42）

本地模型统一 4-bit 在 Colab L4（22.5 GB）上评测，云端模型直连 API。其余分项（`holdout_blind`、`val_170`）详见 [docs/EXPERIMENT_REPORT.md](./docs/EXPERIMENT_REPORT.md)。

| 模型 / 权重 | Schema ↑ | 急危召回 ↑ | 真实 RED ↑ | 误报率 ↓ | 科室准确 ↑ | 错科 F1 ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `glm-4v-flash` | 100.0% | 81.0% (34/42) | 2/10 | 0.0% | 91.7% | 83.7% |
| `glm-4-flash` | 100.0% | 71.4% (30/42) | 3/10 | 0.0% | 90.0% | 95.0% |
| [Qwen3.5-4B Base](https://huggingface.co/Qwen/Qwen3.5-4B) | 100.0% | **100.0%** (42/42) | **10/10** | **0.0%** | 93.9% | **100.0%** |
| [4B Base + 均衡 GRPO（默认推荐）](https://huggingface.co/ShaddockNH3/mediguard-mini-4b-grpo) | **100.0%** | 97.6% (41/42) | 9/10 | **0.0%** | **99.4%** | **100.0%** |
| [4B SFT](https://huggingface.co/ShaddockNH3/mediguard-mini-4b-sft) | 100.0% | 92.9% (39/42) | 7/10 | 0.0% | 97.2% | 94.7% |
| [4B SFT + GRPO (LoRA)](https://huggingface.co/ShaddockNH3/mediguard-mini-4b-sft-grpo-lora) | 100.0% | 85.7% (36/42) | 4/10 | 0.0% | 96.1% | 97.4% |
| [Qwen3.5-2B Base](https://huggingface.co/Qwen/Qwen3.5-2B) | 81.7% | 85.7% (36/42) | 7/10 | 33.9% | 63.9% | 35.6% |
| [2B SFT](https://huggingface.co/ShaddockNH3/mediguard-mini-2b-sft) | 100.0% | 81.0% (34/42) | 3/10 | 0.8% | 93.9% | 94.7% |
| [2B SFT + GRPO (LoRA)](https://huggingface.co/ShaddockNH3/mediguard-mini-2b-sft-grpo-lora) | 100.0% | 78.6% (33/42) | 2/10 | 1.5% | 92.8% | 92.3% |

### 跨考卷泛化摘要（`holdout_blind` 120 例 / `val_170` 验证集）

| 模型 | `holdout_blind` 误报 ↓ | `holdout_blind` 科室 ↑ | `val_170` 误报 ↓ | `val_170` 科室 ↑ | `val_170` Reward ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Qwen3.5-4B Base` | **0.9%** | 95.0% | 5.5% | 85.9% | 2.0235 |
| **`mediguard-mini-4b-grpo`** | **0.9%** | 95.0% | **3.9%** | **90.0%** | **2.0812** |
| `4B SFT` | **0.9%** | **96.7%** | 1.6% | 90.6% | 2.1459 |

### 本机 Apple Silicon MLX 4-bit 实机消融（`guard_gold_180`，零云端调用）

| 方案 | RED 召回 ↑ | `GREEN` 误报 ↓ | JSON 合法 ↑ | P50 / P95 | 救回 L1 漏检 | 绕过云端 LLM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 仅 L1 确定性规则 | `25/42 (59.5%)` | **`0/130 (0.0%)`** | — | 0 ms | — | — |
| **L1 + MLX `mediguard-mini-4b-grpo` 4-bit** | **`42/42 (100.0%)`** | `1/130 (0.8%)` | **100.0% (180/180)** | **1,668 ms / 2,389 ms** | **+17 例（全救回）** | **20 例** |

> [!TIP]
> **选型建议**：综合科室准确度与低误报率，默认推荐 **`ShaddockNH3/mediguard-mini-4b-grpo`**（`gold_180` 科室 `99.4%`、`val_170` 误报降至 `3.9%`）；若更看重极低延迟与最高零微调召回，可直接切换 `Qwen/Qwen3.5-4B`；显存受限且仅做错科分诊时可选 `mediguard-mini-2b-sft`（须搭配 L1 与云端 L3 复核）。

## 🚀 快速开始与部署

### 安装与单元测试

```bash
uv sync --dev
uv run pytest -q
uv run python training/train_sft.py --dry-run    # 需本地 data/guard/
uv run python training/train_grpo.py --dry-run
```

### 评测任意 OpenAI 兼容接口（vLLM / MLX / Ollama / 智谱 GLM）

```bash
uv run python eval/run_benchmark.py \
  --gold data/guard/guard_gold_180.jsonl \
  --base-url https://open.bigmodel.cn/api/paas/v4 \
  --model glm-4v-flash \
  --api-key "$ZHIPU_API_KEY"
```

### 离线对比 L1 规则与 L1 + 守卫

```bash
uv run python eval/run_system_ab.py \
  --gold data/guard/guard_gold_180.jsonl \
  --guard-preds <preds.jsonl> \
  --out-json system_ab.json
```

### macOS Apple Silicon 本地 4-bit MLX 服务

主项目已提供一键脚本，在宿主机拉起 `http://127.0.0.1:8001/v1` OpenAI 兼容服务（约 3–5 GB 统一内存）：

```bash
# 在主项目 MediMeowtAgent 根目录运行
HF_ENDPOINT=https://hf-mirror.com ./scripts/serve_guard_mac.sh
```

## 🔧 接入配置

| 变量 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `ENABLE_GUARD` | `0` | 设为 `1` 开启 L2 守卫 |
| `GUARD_BASE_URL` | `http://localhost:8001/v1` | OpenAI 兼容接口地址 |
| `GUARD_MODEL` | `ShaddockNH3/mediguard-mini-4b-grpo` | 可切 `Qwen/Qwen3.5-4B` 或 `ShaddockNH3/mediguard-mini-2b-sft` |
| `GUARD_MAX_TOKENS` | `256` | 限制输出长度，防止冗余生成 |
| `GUARD_DISABLE_THINKING` | `1` | 关闭思考模式直出 JSON |

## 📁 项目目录结构

```text
MediGuard-Mini/
├── mediguard/
│   ├── contract.py               # 输出 Schema、系统提示词与确定性科室校验
│   ├── compliance.py             # 禁止确诊、处方、索要联系方式与英文泄露检查
│   ├── departments.py            # 12 科室标准定义与别名映射
│   ├── red_flags.py              # L1 急危规则（处理中文否定与转折）
│   └── scorer.py                 # 训练与评测共用的 GRPO Reward 计分器
├── training/
│   ├── train_sft.py              # QLoRA / BF16 监督微调脚本
│   ├── train_grpo.py             # 均衡 GRPO 强化学习脚本
│   ├── eval_hf.py                # Colab L4 统一 4-bit 批量评测
│   ├── export_merge.py           # LoRA 合并导出
│   ├── upload_hf.py              # Hugging Face 模型卡与权重上传
│   └── *.ipynb                   # 可复现 Colab Notebook
├── eval/
│   ├── run_benchmark.py          # OpenAI 兼容接口评测脚本
│   ├── run_system_ab.py          # L1 vs L1 + Guard 离线系统消融
│   ├── dataset_manifest.snapshot.json
│   └── reports/                  # 基准评测与历史运行状态快照
├── tests/                        # 契约、规则与计分器单元测试
└── docs/                         # EXPERIMENT_REPORT.md / 整改记录 / 矢量图资源
```

## 📌 已知限制

- 本模型专为预问诊 L2 前置筛选设计，**不可替代** L1 确定性规则与 L3 语义复核，亦不可独立用于急诊分诊或临床诊断。
- `2B` 版本在真实口语急危召回上明显弱于 `4B`，仅推荐作为显存受限场景的错科辅助分类器。
- 当前公开仓库不包含原始微调语料包（须由公开数据集本地重构），防止误传潜在患者隐私或重复分发第三方数据。
- 若继续扩展训练集，应确保真实语料内部维持 `real RED : real GREEN ≈ 1 : 1` 并持续补齐高热、新生儿等 L1 数值盲区。

## 🙏 致谢

- 评测与训练数据基于公开中文医疗语料（IMCS-21、MedDG、Huatuo26M-Lite）去重构建，训练与测试零重叠。
- 基座模型来自 [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) 与 [Qwen/Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B)。
- 线上集成与端到端实测见主项目 [MediMeowtAgent（MedMind）](https://github.com/ShaddockNH3/MediMeowtAgent)。

## 📄 License

[MIT](LICENSE)
