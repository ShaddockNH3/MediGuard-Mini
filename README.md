# MediGuard-Mini

A lightweight pre-triage safety guard and department-routing toolkit for Chinese outpatient intake, designed to sit between deterministic red-flag rules and a cloud main LLM.

```text
Input -> Redact PII -> L1 Rules (0ms) -> L2 MediGuard (4B/2B) -> L3 Main LLM
```

## Benchmarks

Evaluated on the frozen `guard_gold_180` test set (`RED=42`, 4-bit quantized) using Colab NVIDIA L4 (22.5 GB), PyTorch 2.14.1, transformers 5.27.1, and trl 1.20.0. Full splits (`holdout_blind`, `val_170`), system A/B numbers, and failure analyses live in [docs/EXPERIMENT_REPORT.md](docs/EXPERIMENT_REPORT.md).

| Model | Schema ↑ | RED Recall ↑ | Real RED ↑ | False Pos ↓ | Dept F1 ↑ | Latency ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| glm-4v-flash (API)* | 98.9% | 94.6% (35/37) | — | 2.2% | 85.7% | — |
| Qwen3.5-4B Base | **100.0%** | **100.0%** (42/42) | **10/10** | **0.0%** | **100.0%** | 782 ms |
| Qwen3.5-4B SFT | **100.0%** | 92.9% (39/42) | 7/10 | **0.0%** | 94.7% | 1286 ms |
| Qwen3.5-4B SFT + GRPO | **100.0%** | 85.7% (36/42) | 4/10 | **0.0%** | 97.4% | 1249 ms |
| Qwen3.5-2B Base | 81.7% | 85.7% (36/42) | 7/10 | 33.9% | 35.6% | **481 ms** |
| Qwen3.5-2B SFT | **100.0%** | 81.0% (34/42) | 3/10 | 0.8% | 94.7% | 527 ms |
| Qwen3.5-2B SFT + GRPO | **100.0%** | 78.6% (33/42) | 2/10 | 1.5% | 92.3% | 550 ms |

*\*Earlier cloud baseline run on `RED=37`; re-run `eval/run_benchmark.py` with `ZHIPU_API_KEY` to benchmark `glm-4v-flash` / `glm-4.7` on `RED=42`.*

Key takeaways:

- **Default choice**: zero-shot Qwen3.5-4B Base hits 42/42 red-flag recall with 0% false positives, and runs 38% faster than LoRA-adapted 4B because it skips adapter overhead. Paired with L1 rules, end-to-end recall climbs from 59.5% (25/42) to 100.0% (42/42).
- **Lightweight option**: Qwen3.5-2B SFT (~1.5 GB in 4-bit, 527 ms P50) works for department-mismatch routing and JSON formatting, but misses real-world emergencies (3/10) and must never run without L1 rules and L3 review.
- **Why fine-tuning regressed on real emergencies**: even after balancing the combined dataset, real patient dialogues stayed skewed toward non-urgent cases (6.3:1 in SFT, 4.9:1 in GRPO). Extra training pushed both 2B and 4B to favor conservative predictions on colloquial text.

## Quick Start

```bash
uv sync --dev
uv run pytest -q
uv run python training/train_sft.py --dry-run    # requires local data/guard/
uv run python training/train_grpo.py --dry-run
```

Run an OpenAI-compatible benchmark (works for vLLM, Ollama, or Zhipu GLM API):

```bash
uv run python eval/run_benchmark.py \
  --gold data/guard/guard_gold_180.jsonl \
  --base-url https://open.bigmodel.cn/api/paas/v4 \
  --model glm-4v-flash \
  --api-key "$ZHIPU_API_KEY"
```

Evaluate L1 rules vs L1 + Guard end-to-end:

```bash
uv run python eval/run_system_ab.py \
  --gold data/guard/guard_gold_180.jsonl \
  --guard-preds <preds.jsonl> \
  --out-json system_ab.json
```

## Project Layout

| Path | Description |
| :--- | :--- |
| `mediguard/contract.py` | GuardDecision schema, system prompt, deterministic department check |
| `mediguard/compliance.py` | Checks against diagnosis, prescriptions, contact requests, English leaks |
| `mediguard/red_flags.py` | L1 ESI-inspired rule engine with negation and transition handling |
| `mediguard/scorer.py` | Shared GRPO reward function and evaluation metrics (-2.5 missed RED) |
| `training/` | SFT, GRPO, batched HF eval, adapter merge, Colab notebooks, HF uploader |
| `eval/` | API benchmark runner, system A/B script, manifest snapshots, JSON reports |

## Serving Defaults

Used with [MediMeowtAgent](https://github.com/ShaddockNH3/MediMeowtAgent) via environment variables:

| Variable | Default | Notes |
| :--- | :--- | :--- |
| `ENABLE_GUARD` | `0` | Set to `1` to enable L2 screening |
| `GUARD_BASE_URL` | `http://localhost:8001/v1` | OpenAI-compatible endpoint |
| `GUARD_MODEL` | `Qwen/Qwen3.5-4B` | Pulled directly from Hugging Face |
| `GUARD_MAX_TOKENS` | `256` | Caps output length and tail latency |
| `GUARD_DISABLE_THINKING` | `1` | Disables Qwen3.5 thinking mode for raw JSON |

## Limitations

- This repo does not include patient dialogues or model weights. Research and engineering reference only—not medical advice or diagnosis.
- Public datasets (`IMCS-21`, `MedDG`, `Huatuo26M-Lite`) are used with deduplication and zero train/test overlap.

## License

[MIT](LICENSE)
