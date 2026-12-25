"""生成「跳过 SFT、直接从 Base 跑 1:1 真实池 + -5.0 漏报惩罚 GRPO」的一键 Colab Notebook。

特点：
- 零新增样本、零泄漏：直接基于 Drive 已有的 mediguard_colab_bundle_v3.tar.gz 校验解压；
- 在 Cell 3 自动从现有 grpo_prompts.jsonl 构建真实语料 1:1 均衡池（real RED=72, real GREEN=76）；
- 直接覆盖运行环境里的 mediguard/scorer.py? 不需要！内置独立 runner 精确施加 --missed-red-net -5.0；
- 评测 100% 沿用原始 eval_hf.py（-2.5 口径），保证 Reward 与现有 6 模型严格可比；
- 预计 L4 总耗时约 25-35 分钟（含 100 steps GRPO + 3 套评测 + 合并导出），结束自动断卡。
"""

from __future__ import annotations

import json
from pathlib import Path

EXPECTED_SHA = "cde2e64dc4953d41ef880ce35cf7e30ab4dfbda0b60f94a78cd5fb6ee2b72f83"


def _code_cell(src: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in src.strip("\n").splitlines()],
    }


def _md_cell(src: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in src.strip("\n").splitlines()],
    }


def build_notebook(bundle_sha: str, drive_folder: str = "mediguard-4B-v3") -> dict:
    cells = [
        _md_cell(
            """
# MediGuard-Mini：直接从 Base 跑真实 1:1 均衡 GRPO（漏报 RED 净 -5.0）

- **实验目的**：跳过 SFT（保留 `Qwen3.5-4B` Base 原生 10/10 真实急危直觉与 100% Schema），仅修复已定位的两个根因：
  1. 真实语料内部 `real GREEN : real RED` 从 `4.9:1` 降采样至 **`1.06:1`**（保留全部 31 条硬反例 GREEN + 分层抽取 `meddg/imcs/huatuo` 各 15 条）；
  2. 训练期漏报 `RED` 净惩罚从 `-2.5` 加重到 **`-5.0`**（评测仍用原始 `-2.5` 口径，保证可比）。
- **零新增数据、零泄漏**：直接复用 Drive 现有 `mediguard_colab_bundle_v3.tar.gz`，SHA256 严格校验。
- **预计耗时（L4）**：`4B Base -> GRPO` 约 **25~35 分钟**（含 3 套考卷 + System A/B + 合并导出），结束自动断卡。
            """
        ),
        _code_cell(
            f"""
# Cell 1: 总开关
RUN_4B_BASE_GRPO = True     # 主实验：4B Base -> 真实 1:1 均衡 GRPO（-5.0 漏报惩罚）
RUN_2B_BASE_GRPO = False    # 可选：顺带验一把 2B Base -> 真实 1:1 均衡 GRPO（+15 分钟）

GRPO_MAX_STEPS = '100'
GRPO_TEMPERATURE = '1.0'
GRPO_LR = '1e-5'
GRPO_NUM_GEN = '4'
MISSED_RED_NET = -5.0       # 训练期纯漏报 RED 净得分（评测仍按 -2.5 统一口径）
GREEN_PER_CORPUS = 15       # meddg/imcs/huatuo 普通 GREEN 各留 15 条 + 全部 31 条硬反例 GREEN = 76
MERGE_AFTER_EVAL = True     # 评测后自动合并导出权重到 Drive
AUTO_DISCONNECT = True      # 结束或报错自动释放 GPU

BUNDLE_NAME = 'mediguard_colab_bundle_v3.tar.gz'
EXPECTED_BUNDLE_SHA256 = '{bundle_sha}'
DRIVE_FOLDER = '{drive_folder}'
SEED = 20261224

print(dict(
    RUN_4B_BASE_GRPO=RUN_4B_BASE_GRPO, RUN_2B_BASE_GRPO=RUN_2B_BASE_GRPO,
    GRPO_MAX_STEPS=GRPO_MAX_STEPS, GRPO_TEMPERATURE=GRPO_TEMPERATURE,
    MISSED_RED_NET=MISSED_RED_NET, GREEN_PER_CORPUS=GREEN_PER_CORPUS,
    AUTO_DISCONNECT=AUTO_DISCONNECT,
))
            """
        ),
        _code_cell(
            """
# Cell 2: 探测 GPU / 显存 / bf16 并从 Colab Secrets 读取 HF_TOKEN
import os, subprocess, sys, time
import torch

NB_START_T = time.time()
print('Python:', sys.version)
gpu_info = subprocess.check_output(
    ['nvidia-smi', '--query-gpu=name,memory.total,driver_version', '--format=csv,noheader'],
    text=True,
).strip()
print('GPU:', gpu_info)
cc_major, cc_minor = torch.cuda.get_device_capability(0) if torch.cuda.is_available() else (0, 0)
vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024**3)) if torch.cuda.is_available() else 0.0
use_bf16 = torch.cuda.is_available() and cc_major >= 8 and torch.cuda.is_bf16_supported()
print(f'PyTorch: {torch.__version__} | cc={cc_major}.{cc_minor} | VRAM={vram_gb:.1f}GB | bf16={use_bf16}')

if vram_gb >= 36:
    TIER = 'A100_40G+'
    GRPO_4B_NO_4BIT = True
    GRPO_4B_BS, GRPO_4B_GA, EVAL_BS_4B = 4, 4, '16'
    GRPO_2B_NO_4BIT = True
    GRPO_2B_BS, GRPO_2B_GA, EVAL_BS_2B = 4, 4, '16'
elif vram_gb >= 18:
    TIER = 'L4_22G'
    GRPO_4B_NO_4BIT = False
    GRPO_4B_BS, GRPO_4B_GA, EVAL_BS_4B = 2, 8, '8'
    GRPO_2B_NO_4BIT = True
    GRPO_2B_BS, GRPO_2B_GA, EVAL_BS_2B = 2, 8, '16'
else:
    TIER = 'T4_15G'
    GRPO_4B_NO_4BIT = False
    GRPO_4B_BS, GRPO_4B_GA, EVAL_BS_4B = 1, 16, '4'
    GRPO_2B_NO_4BIT = False
    GRPO_2B_BS, GRPO_2B_GA, EVAL_BS_2B = 1, 16, '8'

print('Hardware tier:', TIER)
try:
    from google.colab import userdata
    tok = userdata.get('HF_TOKEN')
    if tok:
        os.environ['HF_TOKEN'] = tok
        print('HF_TOKEN: 已从 Colab Secrets 加载（未回显）')
    else:
        print('HF_TOKEN: 为空（匿名下载）')
except Exception:
    print('HF_TOKEN: 未设置（匿名下载）')
            """
        ),
        _code_cell(
            """
# Cell 3: 挂载 Drive、校验解压数据包，并构建真实 1:1 均衡 GRPO 提示池
import hashlib, json, os, random, shutil, tarfile
from collections import Counter, defaultdict
from pathlib import Path
from google.colab import drive

if not Path('/content/drive/MyDrive').exists():
    drive.mount('/content/drive')

DRIVE_ROOT = Path('/content/drive/MyDrive') / DRIVE_FOLDER
BUNDLE = DRIVE_ROOT / BUNDLE_NAME
WORKDIR = Path('/content/mediguard_grpo_bal_work')
assert BUNDLE.exists(), f'未找到数据包：{BUNDLE}'

sha = hashlib.sha256(BUNDLE.read_bytes()).hexdigest()
print('Bundle SHA256:', sha)
assert sha == EXPECTED_BUNDLE_SHA256, f'SHA256 不匹配：{sha}'

if WORKDIR.exists():
    shutil.rmtree(WORKDIR)
WORKDIR.mkdir(parents=True, exist_ok=True)
with tarfile.open(BUNDLE, 'r:gz') as tar:
    tar.extractall(WORKDIR)
os.chdir(WORKDIR)

OUT_ROOT = DRIVE_ROOT / 'runs' / 'grpo_balanced_1to1'
OUT_ROOT.mkdir(parents=True, exist_ok=True)

# 1) 生成 val_eval.jsonl
val_lines = []
for l in Path('data/guard/val.jsonl').read_text(encoding='utf-8').splitlines():
    if not l.strip():
        continue
    r = json.loads(l)
    g = dict(r['gold']); g['source'] = r.get('source', g.get('source', ''))
    val_lines.append(json.dumps(g, ensure_ascii=False))
Path('data/guard/val_eval.jsonl').write_text('\\n'.join(val_lines) + '\\n', encoding='utf-8')

# 2) 从现有 grpo_prompts.jsonl 确定性降采样真实普通 GREEN 至 1:1
rng = random.Random(SEED)
raw_rows = [json.loads(l) for l in Path('data/guard/grpo_prompts.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
by_corpus_green = defaultdict(list)
kept = []
for r in raw_rows:
    src = str(r.get('source') or '')
    tri = str(r['gold'].get('expect_triage') or '').upper()
    if src in ('meddg_dev', 'imcs21_dev', 'huatuo26m_lite') and tri == 'GREEN':
        by_corpus_green[src].append(r)
    else:
        kept.append(r)

for src, pool in sorted(by_corpus_green.items()):
    rng.shuffle(pool)
    if src == 'huatuo26m_lite':
        # 尽量跨科室均衡抽取
        by_dept = defaultdict(list)
        for x in pool:
            by_dept[str(x['gold'].get('expect_suggested') or '')].append(x)
        picked = []
        while len(picked) < min(GREEN_PER_CORPUS, len(pool)):
            progressed = False
            for d in sorted(by_dept):
                if by_dept[d] and len(picked) < GREEN_PER_CORPUS:
                    picked.append(by_dept[d].pop())
                    progressed = True
            if not progressed:
                break
        kept.extend(picked)
    else:
        kept.extend(pool[:GREEN_PER_CORPUS])

rng.shuffle(kept)
bal_path = Path('data/guard/grpo_prompts_balanced_1to1.jsonl')
bal_path.write_text('\\n'.join(json.dumps(x, ensure_ascii=False) for x in kept) + '\\n', encoding='utf-8')

dist = Counter()
for x in kept:
    src = str(x.get('source') or '').lower()
    is_real = any(k in src for k in ('meddg', 'imcs', 'huatuo', 'real'))
    dist[('real' if is_real else 'syn', x['gold']['expect_triage'])] += 1
print(f'Balanced pool saved -> {bal_path} (n={len(kept)})')
for k in sorted(dist):
    print(f'  {k}: {dist[k]}')
print('Real GREEN:RED =', f\"{dist[('real','GREEN')]}:{dist[('real','RED')]}\")
            """
        ),
        _code_cell(
            """
# Cell 4: 安装依赖并写入自包含不对称 Reward GRPO 启动器（不破坏包内原评分口径）
!pip install -q -U transformers peft trl datasets bitsandbytes accelerate pyyaml pydantic
import transformers, peft, trl, datasets, bitsandbytes
PKG_VERSIONS = {
    'transformers': transformers.__version__,
    'peft': peft.__version__,
    'trl': trl.__version__,
    'datasets': datasets.__version__,
    'bitsandbytes': bitsandbytes.__version__,
    'torch': torch.__version__,
}
print('versions:', PKG_VERSIONS)

runner_code = '''
from __future__ import annotations
import argparse, inspect, json, sys, time
from pathlib import Path
from typing import Any
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from mediguard.compliance import verify_guard_text
from mediguard.contract import parse_guard_decision
from mediguard.scorer import compute_grpo_reward
from training.train_sft import resolve_lora_target_modules

MISSED_NET = -5.0

def reward_fn(completions: list[Any], gold: list[dict[str, Any]], **kwargs: Any) -> list[float]:
    out: list[float] = []
    shift = MISSED_NET - (-2.5)
    for comp, g in zip(completions, gold, strict=True):
        raw = str(comp[-1].get("content") or "") if isinstance(comp, list) and comp else str(comp or "")
        bd = compute_grpo_reward(raw, g)
        tot = bd.total + (shift if bd.missed_red and bd.schema_valid else 0.0)
        out.append(round(tot, 4))
    return out

def render_prompt(tok: Any, msgs: list[dict[str, str]]) -> str:
    try:
        return str(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False))
    except TypeError:
        return str(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))

def main() -> None:
    global MISSED_NET
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--prompts-file", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--max-steps", type=int, default=100)
    ap.add_argument("--num-generations", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--missed-red-net", type=float, default=-5.0)
    ap.add_argument("--no-4bit", action="store_true")
    ap.add_argument("--seed", type=int, default=20261224)
    args = ap.parse_args()
    MISSED_NET = float(args.missed_red_net)

    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import GRPOConfig, GRPOTrainer

    rows = [json.loads(l) for l in args.prompts_file.read_text(encoding="utf-8").splitlines() if l.strip()]
    tok = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    cc_major = torch.cuda.get_device_capability(0)[0] if torch.cuda.is_available() else 0
    use_bf16 = torch.cuda.is_available() and cc_major >= 8 and torch.cuda.is_bf16_supported()
    dt = torch.bfloat16 if use_bf16 else torch.float16
    kw: dict[str, Any] = {"device_map": "auto", "trust_remote_code": True}
    if args.no_4bit:
        kw["torch_dtype"] = dt
    else:
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dt)
    model = AutoModelForCausalLM.from_pretrained(args.model_path, **kw)
    targets = resolve_lora_target_modules(model, "auto")
    print(f"model={args.model_path} | no_4bit={args.no_4bit} | missed_red_net={MISSED_NET} | targets={targets}")

    ds = Dataset.from_list([{"prompt": render_prompt(tok, r["prompt"]), "gold": r["gold"]} for r in rows])
    peft_cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM", target_modules=targets)
    sig = inspect.signature(GRPOConfig.__init__).parameters
    gkw: dict[str, Any] = {
        "output_dir": str(args.output_dir), "max_steps": args.max_steps,
        "per_device_train_batch_size": args.batch_size, "gradient_accumulation_steps": args.grad_accum,
        "learning_rate": args.lr, "num_generations": args.num_generations, "max_completion_length": 256,
        "temperature": args.temperature, "logging_steps": 10, "save_steps": 50, "save_total_limit": 2,
        "bf16": use_bf16, "fp16": not use_bf16, "gradient_checkpointing": True,
        "optim": "paged_adamw_8bit", "seed": args.seed, "report_to": "none",
    }
    if "gradient_checkpointing_kwargs" in sig:
        gkw["gradient_checkpointing_kwargs"] = {"use_reentrant": False}
    cfg = GRPOConfig(**{k: v for k, v in gkw.items() if k in sig})
    trainer = GRPOTrainer(model=model, reward_funcs=reward_fn, args=cfg, train_dataset=ds, peft_config=peft_cfg, processing_class=tok)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    trainer.train()
    elapsed = time.perf_counter() - t0
    peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
    adapter_dir = args.output_dir / "best_adapter"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(adapter_dir))
    tok.save_pretrained(str(adapter_dir))
    meta = {"model_path": args.model_path, "prompt_count": len(rows), "max_steps": args.max_steps, "missed_red_net": MISSED_NET, "elapsed_s": round(elapsed, 1), "peak_vram_gb": round(peak_gb, 2), "adapter_dir": str(adapter_dir)}
    (args.output_dir / "train_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
'''
Path('training/run_grpo_balanced.py').write_text(runner_code.lstrip(), encoding='utf-8')
print('Wrote training/run_grpo_balanced.py')
            """
        ),
        _code_cell(
            """
# Cell 5: 执行训练、三套考卷统一评测、真实/合成 RED 拆分、System A/B、合并导出与自动断卡
import json, subprocess, traceback
from collections import deque
from pathlib import Path

LOG_PATH = OUT_ROOT / 'run.log'
GOLD_180 = 'data/guard/guard_gold_180.jsonl'
HOLDOUT_120 = 'data/guard/holdout_blind.jsonl'
VAL_EVAL = 'data/guard/val_eval.jsonl'
BAL_PROMPTS = 'data/guard/grpo_prompts_balanced_1to1.jsonl'
STAGE_TIMES = {}

def run_cmd(cmd: list[str], title: str) -> None:
    print(f'\\n=== [{title}] ===')
    print(' '.join(cmd))
    t0 = time.time()
    tail = deque(maxlen=40)
    with LOG_PATH.open('a', encoding='utf-8') as lf:
        lf.write(f'\\n=== [{title}] ===\\n' + ' '.join(cmd) + '\\n')
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line); sys.stdout.flush()
            lf.write(line); tail.append(line)
        rc = proc.wait()
    STAGE_TIMES[title] = round(time.time() - t0, 1)
    if rc != 0:
        raise RuntimeError(f'[{title}] failed (exit={rc})\\n--- LAST LOG ---\\n' + ''.join(tail))

def red_breakdown(preds_path: Path, gold_path: Path, label: str) -> None:
    from mediguard.contract import parse_guard_decision
    gm = {json.loads(l)['id']: json.loads(l) for l in gold_path.read_text(encoding='utf-8').splitlines() if l.strip()}
    sh = st = rh = rt = 0
    for l in preds_path.read_text(encoding='utf-8').splitlines():
        if not l.strip():
            continue
        p = json.loads(l); g = gm.get(p['id'])
        if not g or g.get('expect_triage') != 'RED':
            continue
        is_real = any(k in str(g.get('source') or '').lower() for k in ('meddg','imcs','huatuo','real')) or str(g.get('category') or '').startswith('real_')
        dec, _ = parse_guard_decision(str(p.get('raw_output') or ''))
        ok = bool(dec and dec.triage_level == 'RED')
        if is_real: rt += 1; rh += int(ok)
        else: st += 1; sh += int(ok)
    print(f'[RED 拆分 · {label}] 合成 RED: {sh}/{st} | 真实 RED: {rh}/{rt}')

def run_stage(base_model: str, tag: str, no_4bit: bool, bs: int, ga: int, eval_bs: str) -> None:
    out_dir = OUT_ROOT / tag
    merged_dir = OUT_ROOT / f'{tag}_merged'
    cmd = [
        'python', 'training/run_grpo_balanced.py',
        '--model-path', base_model, '--prompts-file', BAL_PROMPTS, '--output-dir', str(out_dir),
        '--max-steps', GRPO_MAX_STEPS, '--num-generations', GRPO_NUM_GEN,
        '--temperature', GRPO_TEMPERATURE, '--lr', GRPO_LR,
        '--batch-size', str(bs), '--grad-accum', str(ga),
        '--missed-red-net', str(MISSED_RED_NET),
    ]
    if no_4bit:
        cmd.append('--no-4bit')
    run_cmd(cmd, f'GRPO {tag}')
    for sname, spath in [('gold180', GOLD_180), ('holdout120', HOLDOUT_120), ('val170', VAL_EVAL)]:
        run_cmd(['python', 'training/eval_hf.py', '--model', base_model, '--adapter-dir', str(out_dir / 'best_adapter'), '--load-in-4bit', '--gold', spath, '--out-prefix', str(OUT_ROOT / f'eval_{tag}_{sname}'), '--batch-size', eval_bs], f'Eval {tag} {sname}')
    red_breakdown(OUT_ROOT / f'eval_{tag}_gold180_preds.jsonl', Path(GOLD_180), f'{tag} gold180')
    red_breakdown(OUT_ROOT / f'eval_{tag}_val170_preds.jsonl', Path(VAL_EVAL), f'{tag} val170')
    run_cmd(['python', 'eval/run_system_ab.py', '--gold', GOLD_180, '--guard-preds', str(OUT_ROOT / f'eval_{tag}_gold180_preds.jsonl'), '--out-json', str(OUT_ROOT / f'system_ab_{tag}_gold180.json')], f'System A/B {tag}')
    if MERGE_AFTER_EVAL:
        run_cmd(['python', 'training/export_merge.py', '--base-model', base_model, '--adapter-dir', str(out_dir / 'best_adapter'), '--output-dir', str(merged_dir)], f'Merge {tag}')

run_status = {'mode': 'grpo_balanced_1to1', 'gpu_info': gpu_info, 'vram_gb': round(vram_gb, 2), 'tier': TIER, 'packages': PKG_VERSIONS, 'missed_red_net': MISSED_RED_NET, 'ok': False, 'error': ''}

try:
    if RUN_4B_BASE_GRPO:
        run_stage('Qwen/Qwen3.5-4B', '4b_base_grpo_bal', GRPO_4B_NO_4BIT, GRPO_4B_BS, GRPO_4B_GA, EVAL_BS_4B)
    if RUN_2B_BASE_GRPO:
        run_stage('Qwen/Qwen3.5-2B', '2b_base_grpo_bal', GRPO_2B_NO_4BIT, GRPO_2B_BS, GRPO_2B_GA, EVAL_BS_2B)

    print('\\n### 汇总表')
    for tag in ('4b_base_grpo_bal', '2b_base_grpo_bal'):
        for sname in ('gold180', 'holdout120', 'val170'):
            p = OUT_ROOT / f'eval_{tag}_{sname}.json'
            if not p.exists():
                continue
            s = json.loads(p.read_text(encoding='utf-8'))['summary']
            rr = 'N/A' if s['red_flag_recall'] is None else f\"{s['red_flag_recall']*100:.1f}%({s['red_flag_counts']})\"
            print(f\"{tag:<18} {sname:<11} schema={s['schema_valid_rate']*100:5.1f}% red={rr:<13} fp={s['green_false_positive_rate']*100:4.1f}% dept={s['dept_accuracy']*100:5.1f}% f1={(s['mismatch_f1'] or 0)*100:5.1f}% rew={s['avg_reward']:.4f} p50={s['est_latency_p50_ms']}ms\")
    run_status['ok'] = True
except Exception as exc:
    run_status['error'] = f'{type(exc).__name__}: {exc}'
    traceback.print_exc()
finally:
    run_status['stage_times_s'] = STAGE_TIMES
    run_status['total_wall_min'] = round((time.time() - NB_START_T) / 60, 2)
    (OUT_ROOT / 'last_run_status.json').write_text(json.dumps(run_status, ensure_ascii=False, indent=2), encoding='utf-8')
    print('\\n[SAVED] last_run_status.json')
    print(json.dumps(run_status, ensure_ascii=False, indent=2))
    if AUTO_DISCONNECT:
        print('\\n[AUTO_DISCONNECT] 自动释放 Colab GPU...')
        from google.colab import runtime
        runtime.unassign()
            """
        ),
    ]
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
            "accelerator": "GPU",
        },
        "cells": cells,
    }


def main() -> None:
    out = Path(__file__).resolve().parent / "MediGuard_Mini_GRPO_Balanced_Colab.ipynb"
    nb = build_notebook(EXPECTED_SHA)
    out.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"Wrote {out} ({len(nb['cells'])} cells)")


if __name__ == "__main__":
    main()
