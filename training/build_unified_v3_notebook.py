"""生成终局统一 v3 一键收官 Colab Notebook。

覆盖（复用已完成的 4B SFT v3，仅补跑缺失项）：
  1. 4B Base（RED=42 统一考卷 + holdout_120 + val_170）
  2. 4B SFT v3 + GRPO（直接接 Drive 现有 sft_v3_merged，高温 1.0）
  3. 2B Base（RED=42 统一考卷 + holdout_120 + val_170）
  4. 2B SFT v3（1 epoch 原生 BF16 吃满显存，避免熵塌缩 + 合并）
  5. 2B SFT v3 + GRPO（接 2B sft_v3_merged，高温 1.0）
  6. 汇总 6 行终局表 + 全部 System A/B（L1 vs L1+Guard）+ 硬件/耗时元数据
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
            f"""
# MediGuard-Mini 终局统一 `v3` 收官实验（`2B` & `4B` 全链路 + 自动吃满显存）

- **统一数据集**：`v3-4b-real-balanced`（`train=1,459` / `val=170` / `grpo=749`，零泄漏，与已跑完的 `4B SFT v3` 完全同一包）
- **统一考卷**：冻结的 `guard_gold_180.jsonl`（`RED=42`）、`holdout_blind.jsonl`（120 例跨 12 科）、`val_eval.jsonl`（170 例含 10 条真实 `RED`）
- **自动复用已完成项**：直接读取 `MyDrive/{drive_folder}/runs/Qwen__Qwen3.5-4B_4b-v3/sft_v3_merged` 与 `eval_sft_*`，**不重复训练 `4B SFT v3`**
- **自动适配显卡**：根据 `nvidia-smi` / CUDA 显存自动选择 `BF16` / `batch_size` / `no-grad-ckpt`，告别显存闲置
- **安全机制**：从 Colab Secrets 自动读取 `HF_TOKEN`（严禁硬编码）、断点跳过（`SKIP_EXISTING=True`）、实时 `run.log`、结束/报错自动断卡防扣费
- **推荐运行时**：Colab **A100 (40GB)**（最快）或 **L4 (22.5GB)**
            """
        ),
        _code_cell(
            f"""
# Cell 1: 总开关（默认一键补齐全部剩余项，断点续跑安全）
RUN_4B_BASE = True          # 补测 4B Base（RED=42 / holdout_120 / val_170）
RUN_4B_GRPO = True          # 从现有 sft_v3_merged 接高温 GRPO（temperature=1.0）
RUN_2B_BASE = True          # 评测 2B Base（RED=42 / holdout_120 / val_170）
RUN_2B_SFT = True           # 2B SFT v3（1 epoch 轻对齐保熵 + 合并）
RUN_2B_GRPO = True          # 从 2B sft_v3_merged 接高温 GRPO（temperature=1.0）

SFT_2B_EPOCHS = '1'         # 1 epoch 保住策略熵，避免 v2 的 0.029 熵塌缩
SFT_2B_LR = '1e-4'
GRPO_MAX_STEPS = '100'
GRPO_TEMPERATURE = '1.0'
GRPO_NUM_GEN = '4'
SKIP_EXISTING = True        # 目标 JSON 已存在时自动跳过，方便断点续跑
MERGE_GRPO_4B = False       # True 会额外合并导出 4B GRPO 完整权重（约 +8GB Drive 空间）
MERGE_GRPO_2B = False       # True 会额外合并导出 2B GRPO 完整权重（约 +4GB Drive 空间）
AUTO_DISCONNECT = True      # 结束或报错后自动释放 GPU，防忘关机白烧额度

BUNDLE_NAME = 'mediguard_colab_bundle_v3.tar.gz'
EXPECTED_BUNDLE_SHA256 = '{bundle_sha}'
DRIVE_FOLDER = '{drive_folder}'
EXISTING_4B_SFT_REL = 'runs/Qwen__Qwen3.5-4B_4b-v3'

print(dict(
    RUN_4B_BASE=RUN_4B_BASE, RUN_4B_GRPO=RUN_4B_GRPO,
    RUN_2B_BASE=RUN_2B_BASE, RUN_2B_SFT=RUN_2B_SFT, RUN_2B_GRPO=RUN_2B_GRPO,
    SFT_2B_EPOCHS=SFT_2B_EPOCHS, GRPO_MAX_STEPS=GRPO_MAX_STEPS,
    GRPO_TEMPERATURE=GRPO_TEMPERATURE, SKIP_EXISTING=SKIP_EXISTING,
    AUTO_DISCONNECT=AUTO_DISCONNECT,
))
            """
        ),
        _code_cell(
            """
# Cell 2: 探测 GPU / 显存 / bf16，自动生成吃满显存的参数档位，并读取 Colab Secrets 的 HF_TOKEN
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
print(f'PyTorch: {torch.__version__} | CUDA: {torch.version.cuda} | cc={cc_major}.{cc_minor} | VRAM={vram_gb:.1f}GB | bf16={use_bf16}')

# 按显存自动选档位：保持 batch_size * grad_accum = 16（可被 num_generations=4 整除）
if vram_gb >= 36:
    TIER = 'A100_40G+'
    SFT_2B_FLAGS = ['--no-4bit', '--no-grad-ckpt', '--batch-size', '8', '--grad-accum', '2']
    GRPO_2B_FLAGS = ['--no-4bit', '--batch-size', '4', '--grad-accum', '4']
    GRPO_4B_FLAGS = ['--no-4bit', '--batch-size', '4', '--grad-accum', '4']
    EVAL_BS_2B = '16'
    EVAL_BS_4B = '16'
elif vram_gb >= 18:
    TIER = 'L4_22G'
    SFT_2B_FLAGS = ['--no-4bit', '--no-grad-ckpt', '--batch-size', '4', '--grad-accum', '4']
    GRPO_2B_FLAGS = ['--no-4bit', '--batch-size', '2', '--grad-accum', '8']
    GRPO_4B_FLAGS = ['--batch-size', '2', '--grad-accum', '8']
    EVAL_BS_2B = '16'
    EVAL_BS_4B = '8'
else:
    TIER = 'T4_15G'
    SFT_2B_FLAGS = ['--batch-size', '2', '--grad-accum', '8']
    GRPO_2B_FLAGS = ['--batch-size', '1', '--grad-accum', '16']
    GRPO_4B_FLAGS = ['--batch-size', '1', '--grad-accum', '16']
    EVAL_BS_2B = '8'
    EVAL_BS_4B = '4'

print('Auto hardware tier:', TIER)
print('  SFT_2B_FLAGS :', SFT_2B_FLAGS)
print('  GRPO_2B_FLAGS:', GRPO_2B_FLAGS)
print('  GRPO_4B_FLAGS:', GRPO_4B_FLAGS)
print('  EVAL_BS      :', {'2B': EVAL_BS_2B, '4B': EVAL_BS_4B})

try:
    from google.colab import userdata
    tok = userdata.get('HF_TOKEN')
    if tok:
        os.environ['HF_TOKEN'] = tok
        print('HF_TOKEN: 已从 Colab Secrets 加载（未回显）')
    else:
        print('HF_TOKEN: Secrets 中为空（匿名下载，略慢）')
except Exception:
    print('HF_TOKEN: 未设置（匿名下载，略慢但可用）')
            """
        ),
        _code_cell(
            """
# Cell 3: 挂载 Google Drive，校验解压 v3 数据包，并确认已有 4B SFT v3 产物
import hashlib, json, os, shutil, tarfile
from pathlib import Path
from google.colab import drive

if not Path('/content/drive/MyDrive').exists():
    drive.mount('/content/drive')

DRIVE_ROOT = Path('/content/drive/MyDrive') / DRIVE_FOLDER
BUNDLE = DRIVE_ROOT / BUNDLE_NAME
EXISTING_4B_DIR = DRIVE_ROOT / EXISTING_4B_SFT_REL
EXISTING_4B_MERGED = EXISTING_4B_DIR / 'sft_v3_merged'
WORKDIR = Path('/content/mediguard_unified_v3_work')

assert BUNDLE.exists(), f'未找到数据包：{BUNDLE}'
sha = hashlib.sha256(BUNDLE.read_bytes()).hexdigest()
print('Bundle SHA256:', sha)
assert sha == EXPECTED_BUNDLE_SHA256, f'SHA256 不匹配！期望 {EXPECTED_BUNDLE_SHA256}，实际 {sha}'

if RUN_4B_GRPO:
    assert EXISTING_4B_MERGED.exists(), f'未找到已合并的 4B SFT v3：{EXISTING_4B_MERGED}'
    print('已确认复用 4B SFT v3 合并权重:', EXISTING_4B_MERGED)

if WORKDIR.exists():
    shutil.rmtree(WORKDIR)
WORKDIR.mkdir(parents=True, exist_ok=True)
with tarfile.open(BUNDLE, 'r:gz') as tar:
    tar.extractall(WORKDIR)

os.chdir(WORKDIR)
OUT_ROOT = DRIVE_ROOT / 'runs' / 'unified_v3'
OUT_ROOT.mkdir(parents=True, exist_ok=True)

GOLD_180 = 'data/guard/guard_gold_180.jsonl'
HOLDOUT_120 = 'data/guard/holdout_blind.jsonl'
VAL_EVAL = 'data/guard/val_eval.jsonl'

val_lines = []
for l in Path('data/guard/val.jsonl').read_text(encoding='utf-8').splitlines():
    if not l.strip():
        continue
    r = json.loads(l)
    g = dict(r['gold'])
    g['source'] = r.get('source', g.get('source', ''))
    val_lines.append(json.dumps(g, ensure_ascii=False))
Path(VAL_EVAL).write_text('\\n'.join(val_lines) + '\\n', encoding='utf-8')
print('CWD:', os.getcwd(), '| OUT_ROOT:', OUT_ROOT, '| val_eval:', len(val_lines))
            """
        ),
        _code_cell(
            """
# Cell 4: 安装依赖与零 GPU 数据契约自检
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
!python training/train_sft.py --dry-run --base-model Qwen/Qwen3.5-2B
!python training/train_grpo.py --dry-run
            """
        ),
        _code_cell(
            """
# Cell 5: 统一执行引擎（断点续跑 + 流式 run.log + 6 行终局表 + System A/B + 自动断卡）
import json, subprocess, traceback
from collections import deque
from pathlib import Path

LOG_PATH = OUT_ROOT / 'run.log'
STAGE_TIMES = {}

def run_cmd(cmd: list[str], title: str) -> None:
    print(f'\\n=== [{title}] ===')
    print(' '.join(cmd))
    t0 = time.time()
    tail = deque(maxlen=40)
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
    STAGE_TIMES[title] = round(time.time() - t0, 1)
    if rc != 0:
        raise RuntimeError(f'[{title}] failed (exit={rc})\\n--- LAST LOG ---\\n' + ''.join(tail))

def eval_suite(model: str, prefix_tag: str, batch_size: str, adapter_dir: Path | None = None) -> None:
    # 全部评测统一 --load-in-4bit，与既有 4B SFT v3 严格同口径
    splits = [
        ('gold180', GOLD_180),
        ('holdout120', HOLDOUT_120),
        ('val170', VAL_EVAL),
    ]
    for sname, spath in splits:
        out_prefix = OUT_ROOT / f'eval_{prefix_tag}_{sname}'
        out_json = Path(str(out_prefix) + '.json')
        if SKIP_EXISTING and out_json.exists():
            print(f'[SKIP] {out_json.name} 已存在')
            continue
        cmd = ['python', 'training/eval_hf.py', '--model', model, '--load-in-4bit', '--gold', spath, '--out-prefix', str(out_prefix), '--batch-size', batch_size]
        if adapter_dir is not None:
            cmd.extend(['--adapter-dir', str(adapter_dir)])
        run_cmd(cmd, f'Eval {prefix_tag} {sname}')

    print_real_red_breakdown(OUT_ROOT / f'eval_{prefix_tag}_gold180_preds.jsonl', Path(GOLD_180), f'{prefix_tag} gold180')
    print_real_red_breakdown(OUT_ROOT / f'eval_{prefix_tag}_val170_preds.jsonl', Path(VAL_EVAL), f'{prefix_tag} val170')
    preds_g = OUT_ROOT / f'eval_{prefix_tag}_gold180_preds.jsonl'
    ab_json = OUT_ROOT / f'system_ab_{prefix_tag}_gold180.json'
    if preds_g.exists() and Path('eval/run_system_ab.py').exists() and not (SKIP_EXISTING and ab_json.exists()):
        run_cmd(['python', 'eval/run_system_ab.py', '--gold', GOLD_180, '--guard-preds', str(preds_g), '--out-json', str(ab_json)], f'System A/B {prefix_tag}')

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
        cat = str(g.get('category') or '').lower()
        is_real = any(k in src for k in ('meddg', 'imcs', 'huatuo', 'real')) or cat.startswith('real_')
        dec, _ = parse_guard_decision(str(p.get('raw_output') or ''))
        ok = bool(dec and str(dec.triage_level).upper() == 'RED')
        if is_real:
            real_tot += 1
            real_hit += int(ok)
        else:
            syn_tot += 1
            syn_hit += int(ok)
    print(f'[RED 拆分 · {label}] 合成 RED: {syn_hit}/{syn_tot} | 真实 RED: {real_hit}/{real_tot}')

def print_unified_table() -> None:
    entries = [
        ('2B Base',       OUT_ROOT / 'eval_2b_base_gold180.json',      OUT_ROOT / 'eval_2b_base_holdout120.json',      OUT_ROOT / 'eval_2b_base_val170.json'),
        ('2B SFT v3',     OUT_ROOT / 'eval_2b_sft_v3_gold180.json',    OUT_ROOT / 'eval_2b_sft_v3_holdout120.json',    OUT_ROOT / 'eval_2b_sft_v3_val170.json'),
        ('2B GRPO v3',    OUT_ROOT / 'eval_2b_grpo_v3_gold180.json',   OUT_ROOT / 'eval_2b_grpo_v3_holdout120.json',   OUT_ROOT / 'eval_2b_grpo_v3_val170.json'),
        ('4B Base',       OUT_ROOT / 'eval_4b_base_gold180.json',      OUT_ROOT / 'eval_4b_base_holdout120.json',      OUT_ROOT / 'eval_4b_base_val170.json'),
        ('4B SFT v3*',    EXISTING_4B_DIR / 'eval_sft_gold180.json',   EXISTING_4B_DIR / 'eval_sft_holdout120.json',   EXISTING_4B_DIR / 'eval_sft_val170.json'),
        ('4B GRPO v3',    OUT_ROOT / 'eval_4b_grpo_v3_gold180.json',   OUT_ROOT / 'eval_4b_grpo_v3_holdout120.json',   OUT_ROOT / 'eval_4b_grpo_v3_val170.json'),
    ]
    for title, idx in [('gold_180 (RED=42)', 1), ('holdout_120 (跨12科)', 2), ('val_170 (含10真实RED)', 3)]:
        print(f'\\n### 汇总：{title}')
        print(f\"{'Stage':<14} {'Schema':>7} {'RED_Rec':>14} {'G_FP':>7} {'Dept':>7} {'MM_F1':>7} {'Clean':>7} {'Reward':>8}\")
        print('-' * 80)
        for ent in entries:
            p = ent[idx]
            if not p.exists():
                continue
            s = json.loads(p.read_text(encoding='utf-8'))['summary']
            rr = 'N/A' if s['red_flag_recall'] is None else f\"{s['red_flag_recall']*100:5.1f}%({s['red_flag_counts']})\"
            gfp = 'N/A' if s['green_false_positive_rate'] is None else f\"{s['green_false_positive_rate']*100:5.1f}%\"
            print(f\"{ent[0]:<14} {s['schema_valid_rate']*100:6.1f}% {rr:>14} {gfp:>7} {(s['dept_accuracy'] or 0)*100:6.1f}% {(s['mismatch_f1'] or 0)*100:6.1f}% {s['compliance_clean_rate']*100:6.1f}% {s['avg_reward']:8.4f}\")

run_status = {
    'mode': 'unified_v3',
    'gpu_info': gpu_info,
    'vram_gb': round(vram_gb, 2),
    'cc': f'{cc_major}.{cc_minor}',
    'tier': TIER,
    'packages': PKG_VERSIONS,
    'ok': False,
    'error': '',
}

sft_2b_dir = OUT_ROOT / '2b_sft_v3'
sft_2b_merged = OUT_ROOT / '2b_sft_v3_merged'
grpo_2b_dir = OUT_ROOT / '2b_grpo_v3'
grpo_2b_merged = OUT_ROOT / '2b_grpo_v3_merged'
grpo_4b_dir = OUT_ROOT / '4b_grpo_v3'
grpo_4b_merged = OUT_ROOT / '4b_grpo_v3_merged'

try:
    # 1. 4B Base（RED=42 统一考卷基准）
    if RUN_4B_BASE:
        eval_suite('Qwen/Qwen3.5-4B', '4b_base', EVAL_BS_4B)

    # 2. 4B SFT v3 + GRPO（直接复用已完成的 4B SFT v3 合并权重）
    if RUN_4B_GRPO:
        if not (SKIP_EXISTING and (grpo_4b_dir / 'best_adapter' / 'adapter_config.json').exists()):
            run_cmd([
                'python', 'training/train_grpo.py',
                '--model-path', str(EXISTING_4B_MERGED),
                '--max-steps', GRPO_MAX_STEPS,
                '--temperature', GRPO_TEMPERATURE,
                '--num-generations', GRPO_NUM_GEN,
                *GRPO_4B_FLAGS,
                '--output-dir', str(grpo_4b_dir),
            ], 'GRPO 4B v3')
        else:
            print('[SKIP] 4b_grpo_v3/best_adapter 已存在')
        eval_suite(str(EXISTING_4B_MERGED), '4b_grpo_v3', EVAL_BS_4B, adapter_dir=grpo_4b_dir / 'best_adapter')
        if MERGE_GRPO_4B and not (SKIP_EXISTING and grpo_4b_merged.exists()):
            run_cmd(['python', 'training/export_merge.py', '--base-model', str(EXISTING_4B_MERGED), '--adapter-dir', str(grpo_4b_dir / 'best_adapter'), '--output-dir', str(grpo_4b_merged)], 'Merge GRPO 4B v3')

    # 3. 2B Base（RED=42 统一考卷基准）
    if RUN_2B_BASE:
        eval_suite('Qwen/Qwen3.5-2B', '2b_base', EVAL_BS_2B)

    # 4. 2B SFT v3（1 epoch 轻对齐保熵，L4/A100 自动 BF16 吃满显存）
    if RUN_2B_SFT:
        if not (SKIP_EXISTING and (sft_2b_dir / 'best_adapter' / 'adapter_config.json').exists()):
            run_cmd([
                'python', 'training/train_sft.py',
                '--base-model', 'Qwen/Qwen3.5-2B',
                '--epochs', SFT_2B_EPOCHS,
                '--lr', SFT_2B_LR,
                *SFT_2B_FLAGS,
                '--output-dir', str(sft_2b_dir),
            ], 'SFT 2B v3 (1ep)')
        else:
            print('[SKIP] 2b_sft_v3/best_adapter 已存在')
        eval_suite('Qwen/Qwen3.5-2B', '2b_sft_v3', EVAL_BS_2B, adapter_dir=sft_2b_dir / 'best_adapter')
        if not (SKIP_EXISTING and (sft_2b_merged / 'config.json').exists()):
            run_cmd(['python', 'training/export_merge.py', '--base-model', 'Qwen/Qwen3.5-2B', '--adapter-dir', str(sft_2b_dir / 'best_adapter'), '--output-dir', str(sft_2b_merged)], 'Merge SFT 2B v3')
        else:
            print('[SKIP] 2b_sft_v3_merged 已存在')

    # 5. 2B SFT v3 + GRPO（从 2B sft_v3_merged 接高温 GRPO）
    if RUN_2B_GRPO:
        assert (sft_2b_merged / 'config.json').exists(), f'未找到 2B 合并权重：{sft_2b_merged}'
        if not (SKIP_EXISTING and (grpo_2b_dir / 'best_adapter' / 'adapter_config.json').exists()):
            run_cmd([
                'python', 'training/train_grpo.py',
                '--model-path', str(sft_2b_merged),
                '--max-steps', GRPO_MAX_STEPS,
                '--temperature', GRPO_TEMPERATURE,
                '--num-generations', GRPO_NUM_GEN,
                *GRPO_2B_FLAGS,
                '--output-dir', str(grpo_2b_dir),
            ], 'GRPO 2B v3')
        else:
            print('[SKIP] 2b_grpo_v3/best_adapter 已存在')
        eval_suite(str(sft_2b_merged), '2b_grpo_v3', EVAL_BS_2B, adapter_dir=grpo_2b_dir / 'best_adapter')
        if MERGE_GRPO_2B and not (SKIP_EXISTING and grpo_2b_merged.exists()):
            run_cmd(['python', 'training/export_merge.py', '--base-model', str(sft_2b_merged), '--adapter-dir', str(grpo_2b_dir / 'best_adapter'), '--output-dir', str(grpo_2b_merged)], 'Merge GRPO 2B v3')

    # 顺手补跑既有 4B SFT v3 的 System A/B（本地也跑过，这里归档一份）
    ex_preds = EXISTING_4B_DIR / 'eval_sft_gold180_preds.jsonl'
    ex_ab = OUT_ROOT / 'system_ab_4b_sft_v3_gold180.json'
    if ex_preds.exists() and not (SKIP_EXISTING and ex_ab.exists()):
        run_cmd(['python', 'eval/run_system_ab.py', '--gold', GOLD_180, '--guard-preds', str(ex_preds), '--out-json', str(ex_ab)], 'System A/B 4b_sft_v3')

    print_unified_table()
    run_status['ok'] = True
except Exception as exc:
    run_status['error'] = f'{type(exc).__name__}: {exc}'
    traceback.print_exc()
finally:
    run_status['stage_times_s'] = STAGE_TIMES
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
    repo_root = Path(__file__).resolve().parent.parent
    out_nb = repo_root / "training" / "MediGuard_Mini_Unified_v3_Colab.ipynb"
    nb = build_notebook(EXPECTED_SHA)
    out_nb.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"Wrote {out_nb} (SHA256={EXPECTED_SHA})")


if __name__ == "__main__":
    main()
