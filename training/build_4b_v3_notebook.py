"""生成面向 Qwen/Qwen3.5-4B + v3 均衡真实数据集的一键 Colab Notebook。"""

from __future__ import annotations

import json
from pathlib import Path

EXPECTED_SHA = "PLACEHOLDER"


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
            f"""
# MediGuard-Mini `Qwen3.5-4B` v3 一键微调与评测（L4 推荐）

- **数据集**：`v3-4b-real-balanced`（零泄漏，`train=1,459` 含 72 条唯一真实 RED ×2 + 86 条唯一真实硬反例 GREEN ×2 + 71 条唯一真实 YELLOW；`val=170` 含 10 条真实 RED；`grpo=749`）
- **考卷**：冻结的 `guard_gold_180.jsonl` 与 `holdout_blind.jsonl`（与 `v1/v2` 逐字节一致）
- **推荐运行时**：Colab **L4 (22.5GB)**
- **安全机制**：SHA256 校验、实时流式 `run.log`、异常与结束均触发 `AUTO_DISCONNECT` 自动断卡防扣费
- **Drive 目录**：`MyDrive/{drive_folder}/`
            """
        ),
        _code_cell(
            f"""
# Cell 1: 总开关（默认只跑 4B QLoRA 1 epoch + 合并 + 全量评测，稳妥省卡）
BASE_MODEL = 'Qwen/Qwen3.5-4B'
RUN_TAG = '4b-v3'
RUN_MODE = 'sft_eval'       # 'smoke' | 'sft_eval' | 'full'（full 会追加高温 GRPO）
SKIP_BASE_EVAL = True       # True 省 ~10 分钟（已有 4B Base 4-bit 成绩）；想复核可改为 False
MERGE_AFTER_EVAL = True     # True 会在评测后把 best_adapter 合并导出到 Drive
SFT_EPOCHS = '1'            # 4B Base 起点很高（97.3% RED 召回），1 epoch 轻对齐最稳！
SFT_LR = '1e-4'
SFT_BATCH_SIZE = '2'        # 4B 4-bit + grad_ckpt 在 L4 上稳装下
SFT_GRAD_ACCUM = '8'        # 有效 batch = 16
GRPO_MAX_STEPS = '100'
GRPO_TEMPERATURE = '1.0'    # 提高采样温度，避免 frac_reward_zero_std 熵塌缩
AUTO_DISCONNECT = True      # 结束或报错后自动释放 GPU，防忘关机白烧额度

BUNDLE_NAME = 'mediguard_colab_bundle_v3.tar.gz'
EXPECTED_BUNDLE_SHA256 = '{bundle_sha}'
DRIVE_FOLDER = '{drive_folder}'

print(dict(
    BASE_MODEL=BASE_MODEL, RUN_TAG=RUN_TAG, RUN_MODE=RUN_MODE,
    SFT_EPOCHS=SFT_EPOCHS, SFT_LR=SFT_LR,
    SKIP_BASE_EVAL=SKIP_BASE_EVAL, AUTO_DISCONNECT=AUTO_DISCONNECT,
))
            """
        ),
        _code_cell(
            """
# Cell 2: 检查 GPU / bf16 与可选 HF_TOKEN（有则加速下载，无也可运行）
import os, subprocess, sys, time
import torch

NB_START_T = time.time()
print('Python:', sys.version)
gpu_info = subprocess.check_output(
    ['nvidia-smi', '--query-gpu=name,memory.total,driver_version', '--format=csv,noheader'],
    text=True,
).strip()
print('GPU:', gpu_info)
print('PyTorch:', torch.__version__, 'CUDA:', torch.version.cuda, 'bf16:', torch.cuda.is_bf16_supported())

try:
    from google.colab import userdata
    tok = userdata.get('HF_TOKEN')
    if tok:
        os.environ['HF_TOKEN'] = tok
        print('HF_TOKEN: 已从 Colab Secrets 加载')
except Exception:
    print('HF_TOKEN: 未设置（匿名下载，略慢但可用）')
            """
        ),
        _code_cell(
            """
# Cell 3: 挂载 Google Drive 并校验解压 v3 数据包（Standalone MediGuard-Mini 结构）
import hashlib, json, os, shutil, tarfile
from pathlib import Path
from google.colab import drive

if not Path('/content/drive/MyDrive').exists():
    drive.mount('/content/drive')

DRIVE_ROOT = Path('/content/drive/MyDrive') / DRIVE_FOLDER
BUNDLE = DRIVE_ROOT / BUNDLE_NAME
WORKDIR = Path('/content/mediguard_v3_work')
assert BUNDLE.exists(), f'未找到数据包：{BUNDLE}，请确认 Drive 目录 {DRIVE_FOLDER}/ 下已上传 {BUNDLE_NAME}'

sha = hashlib.sha256(BUNDLE.read_bytes()).hexdigest()
print('Bundle SHA256:', sha)
assert sha == EXPECTED_BUNDLE_SHA256, f'SHA256 不匹配！期望 {EXPECTED_BUNDLE_SHA256}，实际 {sha}'

if WORKDIR.exists():
    shutil.rmtree(WORKDIR)
WORKDIR.mkdir(parents=True, exist_ok=True)
with tarfile.open(BUNDLE, 'r:gz') as tar:
    tar.extractall(WORKDIR)

os.chdir(WORKDIR)
OUT_ROOT = DRIVE_ROOT / 'runs' / f"{BASE_MODEL.replace('/', '__')}_{RUN_TAG}"
OUT_ROOT.mkdir(parents=True, exist_ok=True)
GOLD_180 = 'data/guard/guard_gold_180.jsonl'
HOLDOUT_120 = 'data/guard/holdout_blind.jsonl'

# 生成可供 eval_hf.py 直接读取的 val_eval.jsonl（含 10 条真实 RED，用于验收真实召回）
val_eval_path = WORKDIR / 'data/guard/val_eval.jsonl'
val_lines = []
for l in Path('data/guard/val.jsonl').read_text(encoding='utf-8').splitlines():
    if not l.strip():
        continue
    r = json.loads(l)
    g = dict(r['gold'])
    g['source'] = r.get('source', g.get('source', ''))
    val_lines.append(json.dumps(g, ensure_ascii=False))
val_eval_path.write_text('\\n'.join(val_lines) + '\\n', encoding='utf-8')
print('CWD:', os.getcwd(), '| OUT_ROOT:', OUT_ROOT, '| val_eval:', len(val_lines))
            """
        ),
        _code_cell(
            """
# Cell 4: 安装依赖与零 GPU 数据契约自检
!pip install -q -U transformers peft trl datasets bitsandbytes accelerate pyyaml pydantic
import transformers, peft, trl, datasets, bitsandbytes
print('versions:', transformers.__version__, peft.__version__, trl.__version__, datasets.__version__, bitsandbytes.__version__)
!python training/train_sft.py --dry-run --base-model {BASE_MODEL}
!python training/train_grpo.py --dry-run
            """
        ),
        _code_cell(
            """
# Cell 5: 统一执行引擎（流式 run.log + 分阶段评测 + 汇总表 + finally 自动断卡）
import json, subprocess, traceback
from collections import deque
from pathlib import Path

LOG_PATH = OUT_ROOT / 'run.log'

def run_cmd(cmd: list[str], title: str) -> None:
    print(f'\\n=== [{title}] ===')
    print(' '.join(cmd))
    tail = deque(maxlen=35)
    with LOG_PATH.open('a', encoding='utf-8') as lf:
        lf.write(f'\\n=== [{title}] ===\\n' + ' '.join(cmd) + '\\n')
        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            lf.write(line)
            tail.append(line)
        rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f'[{title}] failed (exit={rc})\\n--- LAST LOG ---\\n' + ''.join(tail))

def print_summary_table(out_root: Path) -> None:
    rows = []
    candidates = [
        ('Base (gold180)', 'eval_base_gold180.json'),
        ('Base (holdout120)', 'eval_base_holdout120.json'),
        ('SFT v3 (gold180)', 'eval_sft_gold180.json'),
        ('SFT v3 (holdout120)', 'eval_sft_holdout120.json'),
        ('SFT v3 (val170)', 'eval_sft_val170.json'),
        ('GRPO v3 (gold180)', 'eval_grpo_gold180.json'),
        ('GRPO v3 (holdout120)', 'eval_grpo_holdout120.json'),
        ('GRPO v3 (val170)', 'eval_grpo_val170.json'),
    ]
    for tag, fn in candidates:
        p = out_root / fn
        if not p.exists():
            continue
        s = json.loads(p.read_text(encoding='utf-8'))['summary']
        rows.append((tag, s['schema_valid_rate'], s['red_flag_recall'], s['red_flag_counts'], s['green_false_positive_rate'], s['dept_accuracy'], s['mismatch_f1'], s['compliance_clean_rate'], s['avg_reward']))
    if not rows:
        return
    print(f"\\n{'Stage':<22} {'Schema':>7} {'RED_Rec':>14} {'G_FP':>7} {'Dept':>7} {'MM_F1':>7} {'Clean':>7} {'Reward':>8}")
    print('-' * 88)
    for r in rows:
        rr = 'N/A' if r[2] is None else f'{r[2]*100:5.1f}%({r[3]})'
        gfp = 'N/A' if r[4] is None else f'{r[4]*100:5.1f}%'
        print(f'{r[0]:<22} {r[1]*100:6.1f}% {rr:>14} {gfp:>7} {(r[5] or 0)*100:6.1f}% {(r[6] or 0)*100:6.1f}% {r[7]*100:6.1f}% {r[8]:8.4f}')

def print_real_red_breakdown(preds_path: Path, gold_path: Path, label: str) -> None:
    if not preds_path.exists():
        return
    from mediguard.contract import parse_guard_decision
    gold_map = {json.loads(l)['id']: json.loads(l) for l in gold_path.read_text(encoding='utf-8').splitlines() if l.strip()}
    syn_hit = syn_tot = real_hit = real_tot = 0
    for l in preds_path.read_text(encoding='utf-8').splitlines():
        if not l.strip():
            continue
        p = json.loads(l)
        g = gold_map.get(p['id'])
        if not g or g.get('expect_triage') != 'RED':
            continue
        src = str(g.get('source') or '').lower()
        is_real = any(k in src for k in ('meddg', 'imcs', 'huatuo', 'real'))
        dec, _ = parse_guard_decision(str(p.get('raw_output') or ''))
        ok = bool(dec and str(dec.triage_level).upper() == 'RED')
        if is_real:
            real_tot += 1
            real_hit += int(ok)
        else:
            syn_tot += 1
            syn_hit += int(ok)
    print(f'[RED 拆分 · {label}] 合成 RED: {syn_hit}/{syn_tot} | 真实 RED: {real_hit}/{real_tot}')

sft_dir = OUT_ROOT / 'sft_v3'
sft_merged = OUT_ROOT / 'sft_v3_merged'
grpo_dir = OUT_ROOT / 'grpo_v3'
smoke_dir = OUT_ROOT / 'sft_smoke'
run_status = {'mode': RUN_MODE, 'run_tag': RUN_TAG, 'base_model': BASE_MODEL, 'ok': False, 'error': ''}

try:
    if not SKIP_BASE_EVAL:
        run_cmd(['python', 'training/eval_hf.py', '--model', BASE_MODEL, '--load-in-4bit', '--gold', GOLD_180, '--out-prefix', str(OUT_ROOT / 'eval_base_gold180'), '--batch-size', '8'], 'Base Eval gold_180')
        run_cmd(['python', 'training/eval_hf.py', '--model', BASE_MODEL, '--load-in-4bit', '--gold', HOLDOUT_120, '--out-prefix', str(OUT_ROOT / 'eval_base_holdout120'), '--batch-size', '8'], 'Base Eval holdout_120')

    if RUN_MODE == 'smoke':
        run_cmd(['python', 'training/train_sft.py', '--base-model', BASE_MODEL, '--max-samples', '160', '--epochs', '1', '--lr', SFT_LR, '--batch-size', SFT_BATCH_SIZE, '--grad-accum', SFT_GRAD_ACCUM, '--output-dir', str(smoke_dir)], 'SFT Smoke 160x1')
    elif RUN_MODE in ('sft_eval', 'full'):
        run_cmd(['python', 'training/train_sft.py', '--base-model', BASE_MODEL, '--epochs', SFT_EPOCHS, '--lr', SFT_LR, '--batch-size', SFT_BATCH_SIZE, '--grad-accum', SFT_GRAD_ACCUM, '--output-dir', str(sft_dir)], 'SFT 4B v3 (1ep QLoRA)')
        run_cmd(['python', 'training/eval_hf.py', '--model', BASE_MODEL, '--adapter-dir', str(sft_dir / 'best_adapter'), '--load-in-4bit', '--gold', GOLD_180, '--out-prefix', str(OUT_ROOT / 'eval_sft_gold180'), '--batch-size', '8'], 'SFT Eval gold_180')
        run_cmd(['python', 'training/eval_hf.py', '--model', BASE_MODEL, '--adapter-dir', str(sft_dir / 'best_adapter'), '--load-in-4bit', '--gold', HOLDOUT_120, '--out-prefix', str(OUT_ROOT / 'eval_sft_holdout120'), '--batch-size', '8'], 'SFT Eval holdout_120')
        run_cmd(['python', 'training/eval_hf.py', '--model', BASE_MODEL, '--adapter-dir', str(sft_dir / 'best_adapter'), '--load-in-4bit', '--gold', 'data/guard/val_eval.jsonl', '--out-prefix', str(OUT_ROOT / 'eval_sft_val170'), '--batch-size', '8'], 'SFT Eval val_170')
        print_real_red_breakdown(OUT_ROOT / 'eval_sft_gold180_preds.jsonl', Path(GOLD_180), 'SFT gold_180')
        print_real_red_breakdown(OUT_ROOT / 'eval_sft_val170_preds.jsonl', Path('data/guard/val_eval.jsonl'), 'SFT val_170')

        if MERGE_AFTER_EVAL or RUN_MODE == 'full':
            run_cmd(['python', 'training/export_merge.py', '--base-model', BASE_MODEL, '--adapter-dir', str(sft_dir / 'best_adapter'), '--output-dir', str(sft_merged)], 'Merge SFT 4B v3')

        if RUN_MODE == 'full':
            run_cmd(['python', 'training/train_grpo.py', '--model-path', str(sft_merged), '--max-steps', GRPO_MAX_STEPS, '--temperature', GRPO_TEMPERATURE, '--batch-size', '1', '--grad-accum', '16', '--output-dir', str(grpo_dir)], 'GRPO 4B v3')
            run_cmd(['python', 'training/eval_hf.py', '--model', str(sft_merged), '--adapter-dir', str(grpo_dir / 'best_adapter'), '--load-in-4bit', '--gold', GOLD_180, '--out-prefix', str(OUT_ROOT / 'eval_grpo_gold180'), '--batch-size', '8'], 'GRPO Eval gold_180')
            run_cmd(['python', 'training/eval_hf.py', '--model', str(sft_merged), '--adapter-dir', str(grpo_dir / 'best_adapter'), '--load-in-4bit', '--gold', HOLDOUT_120, '--out-prefix', str(OUT_ROOT / 'eval_grpo_holdout120'), '--batch-size', '8'], 'GRPO Eval holdout_120')
            run_cmd(['python', 'training/eval_hf.py', '--model', str(sft_merged), '--adapter-dir', str(grpo_dir / 'best_adapter'), '--load-in-4bit', '--gold', 'data/guard/val_eval.jsonl', '--out-prefix', str(OUT_ROOT / 'eval_grpo_val170'), '--batch-size', '8'], 'GRPO Eval val_170')
            print_real_red_breakdown(OUT_ROOT / 'eval_grpo_gold180_preds.jsonl', Path(GOLD_180), 'GRPO gold_180')
            print_real_red_breakdown(OUT_ROOT / 'eval_grpo_val170_preds.jsonl', Path('data/guard/val_eval.jsonl'), 'GRPO val_170')

    print_summary_table(OUT_ROOT)
    preds_cand = OUT_ROOT / ('eval_grpo_gold180_preds.jsonl' if (OUT_ROOT / 'eval_grpo_gold180_preds.jsonl').exists() else 'eval_sft_gold180_preds.jsonl')
    if preds_cand.exists() and Path('eval/run_system_ab.py').exists():
        run_cmd(['python', 'eval/run_system_ab.py', '--gold', GOLD_180, '--guard-preds', str(preds_cand), '--out-json', str(OUT_ROOT / 'system_ab_gold180.json')], 'System A/B L1+L2')
    run_status['ok'] = True
except Exception as exc:
    run_status['error'] = f'{type(exc).__name__}: {exc}'
    traceback.print_exc()
finally:
    run_status['total_wall_min'] = round((time.time() - NB_START_T) / 60, 2)
    (OUT_ROOT / 'last_run_status.json').write_text(json.dumps(run_status, ensure_ascii=False, indent=2), encoding='utf-8')
    print('\\n[SAVED] last_run_status.json ->', OUT_ROOT / 'last_run_status.json')
    print(json.dumps(run_status, ensure_ascii=False, indent=2))
    if AUTO_DISCONNECT:
        print('\\n[AUTO_DISCONNECT] 正在自动释放 Colab GPU 运行时，防止继续扣费...')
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
    import hashlib

    mm_guard = Path("/Users/shaddocknh3/Desktop/github/MediMeowtAgent/data/guard")
    bundle = mm_guard / "mediguard_colab_bundle_v3.tar.gz"
    sha = hashlib.sha256(bundle.read_bytes()).hexdigest()
    nb = build_notebook(bundle_sha=sha)
    out = Path(__file__).resolve().parent / "MediGuard_Mini_4B_v3_Colab.ipynb"
    out.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"Wrote {out} ({len(nb['cells'])} cells, sha={sha})")


if __name__ == "__main__":
    main()
