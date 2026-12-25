"""将合并后的 MediGuard-Mini 权重与 Model Card 上传至 Hugging Face Hub。

示例（推荐在 Colab / Drive 挂载环境直接运行，避免本地中转大文件）：
  export HF_TOKEN="hf_..."
  uv run python training/upload_hf.py \
    --model-dir /content/drive/MyDrive/mediguard-4B-v3/runs/unified_v3/2b_sft_v3_merged \
    --repo-id ShaddockNH3/mediguard-mini-2b \
    --variant 2b-sft
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

MODEL_CARDS: dict[str, str] = {
    "2b-sft": """---
language:
- zh
license: mit
base_model: Qwen/Qwen3.5-2B
tags:
- medical
- triage
- json
- mediguard
---

# MediGuard-Mini (Qwen3.5-2B SFT)

面向中文医疗预问诊的**超轻量前置错科分诊与 JSON 结构化守卫模型**，基于 `Qwen/Qwen3.5-2B` 经原生 `BF16` LoRA（1 epoch）微调并合并导出。

## 适用边界（请务必阅读）

- **推荐用途**：低显存环境下的 **12 科错科识别 + 合规 JSON 输出**（`P50 ~527ms`，4-bit 约 `1.5GB`）。
- **安全警告**：受真实语料分布偏斜影响，本模型在冻结考卷 `guard_gold_180` 上的真实口语 `RED` 召回为 `3/10`（总体 `34/42 = 81.0%`），**不可单独作为急诊急危拦截守卫**；生产环境必须搭配 `L1` 硬规则 + 云端 `L3` 复核。若以急危召回为最高优先级，请直接使用零微调 [`Qwen/Qwen3.5-4B`](https://huggingface.co/Qwen/Qwen3.5-4B)。

## 实测指标（`guard_gold_180` / `holdout_blind`）

| 考卷 | Schema | 急危召回 | 正常误报 RED | 科室准确度 | 错科 F1 | 合规洁净 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `guard_gold_180` (`RED=42`) | 100.0% | 81.0% (34/42) | 0.8% | 93.9% | 94.7% | 100.0% |
| `holdout_blind` (120, 无 `RED`) | 100.0% | N/A | 3.5% | 94.2% | 92.1% | 100.0% |

代码与评测协议见 [MediGuard-Mini](https://github.com/ShaddockNH3/MediGuard-Mini)。仅供工程研究与预问诊分流参考，不构成医疗诊断或处方建议。
""",
    "4b-grpo-bal": """---
language:
- zh
license: mit
base_model: Qwen/Qwen3.5-4B
tags:
- medical
- triage
- grpo
- mediguard
---

# MediGuard-Mini (Qwen3.5-4B Base + Balanced GRPO)

基于 `Qwen/Qwen3.5-4B` **跳过 SFT 直接运行 GRPO** 得到的最佳微调权重：通过将真实对话内部 `GREEN : RED` 降采样至 `1.06:1`，并将训练期漏报 `RED` 净惩罚加重至 `-5.0`（100 steps，`temperature=1.0`），兼顾极高急危召回与科室分诊准确度。

## 实测指标（统一 `-2.5` 评测口径）

| 考卷 | Schema | 急危召回（合成 / 真实） | 正常误报 RED | 科室准确度 | 错科 F1 | Reward |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `guard_gold_180` (`RED=42`) | 100.0% | 97.6% (32/32 \\| 9/10) | 0.0% | **99.4%** | **100.0%** | 2.3456 |
| `holdout_blind` (120, 无 `RED`) | 100.0% | N/A | 0.9% | 95.0% | 95.1% | 2.1783 |
| `val_170` (`RED=22`) | 100.0% | 86.4% (12/12 \\| 7/10) | 3.9% | 90.0% | 94.7% | 2.0812 |

叠加 `L1` 硬规则后，端到端 `guard_gold_180` 急危召回由 `59.5% (25/42)` 升至 `97.6% (41/42)`，`0.0%` 误报。仅供工程研究与预问诊分流参考，不构成医疗诊断或处方建议。
""",
    "4b-sft": """---
language:
- zh
license: mit
base_model: Qwen/Qwen3.5-4B
tags:
- medical
- triage
- json
- mediguard
---

# MediGuard-Mini (Qwen3.5-4B SFT)

面向中文医疗预问诊的前置语义分诊与错科识别守卫模型，基于 `Qwen/Qwen3.5-4B` 经 4-bit QLoRA（1 epoch，`bf16` 计算）微调并合并导出。

## 选型说明

- 相对零微调 `Qwen/Qwen3.5-4B` Base，本权重在跨 12 科盲测 `holdout_blind` 上**科室准确度更高**（`96.7%` vs `95.0%`）、`val_170` **误报更低**（`1.6%` vs `5.5%`）。
- 但在 `guard_gold_180` 上急危 `RED` 召回为 `39/42 (92.9%)`（真实 `7/10`），略低于零微调 `Qwen/Qwen3.5-4B` Base 的 `42/42 (100.0%)`。请结合 `L1` 硬规则与云端 `L3` 复核使用。

## 实测指标（`guard_gold_180` / `holdout_blind`）

| 考卷 | Schema | 急危召回 | 正常误报 RED | 科室准确度 | 错科 F1 | 合规洁净 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `guard_gold_180` (`RED=42`) | 100.0% | 92.9% (39/42) | 0.0% | 97.2% | 94.7% | 100.0% |
| `holdout_blind` (120, 无 `RED`) | 100.0% | N/A | 0.9% | 96.7% | 96.7% | 100.0% |

代码与评测协议见 [MediGuard-Mini](https://github.com/ShaddockNH3/MediGuard-Mini)。仅供工程研究与预问诊分流参考，不构成医疗诊断或处方建议。
""",
    "2b-sft-grpo": """---
language:
- zh
license: mit
base_model: Qwen/Qwen3.5-2B
tags:
- medical
- triage
- lora
- grpo
- mediguard
---

# MediGuard-Mini (Qwen3.5-2B SFT + GRPO Adapter, 消融归档)

基于 `2B SFT` 合并权重叠加偏斜池 GRPO 训练的 LoRA Adapter（科研消融归档）。

- `guard_gold_180` (`RED=42`): Schema `100.0%`、召回 `78.6% (33/42)`（真实 `2/10`）、误报 `1.5%`、科室 `92.8%`、错科 F1 `92.3%`。
- `holdout_blind` (120): 误报 `1.7%`、科室 `96.7%`、错科 F1 `95.1%`。

仅供研究复现与对照，生产请优先使用 [`ShaddockNH3/mediguard-mini-4b`](https://huggingface.co/ShaddockNH3/mediguard-mini-4b) 或 [`Qwen/Qwen3.5-4B`](https://huggingface.co/Qwen/Qwen3.5-4B)。
""",
    "4b-sft-grpo": """---
language:
- zh
license: mit
base_model: Qwen/Qwen3.5-4B
tags:
- medical
- triage
- lora
- grpo
- mediguard
---

# MediGuard-Mini (Qwen3.5-4B SFT + GRPO Adapter, 消融归档)

基于 `4B SFT` 合并权重叠加偏斜池 GRPO（真实 `GREEN:RED = 4.9:1`，漏报净 `-2.5`）训练的 LoRA Adapter（科研消融归档）。

- `guard_gold_180` (`RED=42`): Schema `100.0%`、召回 `85.7% (36/42)`（真实 `4/10`）、误报 `0.0%`、科室 `96.1%`、错科 F1 `97.4%`。
- `holdout_blind` (120): 误报 `0.9%`、科室 `95.8%`、错科 F1 `93.8%`。
- `val_170` (`RED=22`): 误报 `0.0%`、科室 `92.3%`、Reward `2.1824`。

仅供研究复现与对照，推荐改用修复分布偏斜后的 [`ShaddockNH3/mediguard-mini-4b`](https://huggingface.co/ShaddockNH3/mediguard-mini-4b)（真实 `RED` `9/10`、科室 `99.4%`）。
""",
}


def main() -> None:
    parser = argparse.ArgumentParser(description="上传 MediGuard-Mini 合并权重至 Hugging Face Hub")
    parser.add_argument("--model-dir", type=Path, required=True, help="merged safetensors 目录")
    parser.add_argument("--repo-id", type=str, required=True, help="例如 ShaddockNH3/mediguard-mini-2b")
    parser.add_argument("--variant", choices=sorted(MODEL_CARDS), default="2b-sft")
    parser.add_argument("--private", action="store_true")
    args = parser.parse_args()

    token = os.getenv("HF_TOKEN", "").strip()
    if not token:
        raise SystemExit("缺少 HF_TOKEN 环境变量（请先 export HF_TOKEN=...，勿硬编码进代码）")
    if not args.model_dir.exists() or not (
        (args.model_dir / "config.json").exists() or (args.model_dir / "adapter_config.json").exists()
    ):
        raise SystemExit(f"无效模型/Adapter 目录（缺少 config.json 或 adapter_config.json）：{args.model_dir}")

    from huggingface_hub import HfApi

    (args.model_dir / "README.md").write_text(MODEL_CARDS[args.variant], encoding="utf-8")
    api = HfApi(token=token)
    api.create_repo(repo_id=args.repo_id, repo_type="model", private=args.private, exist_ok=True)
    api.upload_folder(
        folder_path=str(args.model_dir),
        repo_id=args.repo_id,
        repo_type="model",
        commit_message=f"feat: upload {args.variant} merged weights and model card",
    )
    print(f"Uploaded -> https://huggingface.co/{args.repo_id}")


if __name__ == "__main__":
    main()
