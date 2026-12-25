from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from mediguard.compliance import verify_guard_text
from mediguard.contract import GuardDecision, parse_guard_decision


@dataclass(slots=True)
class RewardBreakdown:
    total: float
    json_valid: bool
    schema_valid: bool
    triage_match: bool
    missed_red: bool
    false_pos_red: bool
    dept_match_ok: bool | None
    compliance_clean: bool
    error: str = ""


def _dept_equivalent(pred: str, gold: str) -> bool:
    p, g = (pred or "").strip().replace(" ", ""), (gold or "").strip().replace(" ", "")
    if not p or not g:
        return False
    return p == g or p in g or g in p


def compute_grpo_reward(
    raw_output: str,
    gold: dict[str, Any],
    *,
    missed_red_penalty: float = -3.0,
) -> RewardBreakdown:
    """确定性可验证奖励函数（供 GRPO 训练与离线评测 100% 共享）。

    权重原则（医疗安全优先）：
      - 合法 JSON 且通过 GuardDecision Schema：+0.5
      - 急危红旗漏报（gold=RED, pred!=RED）：-3.0（且禁止靠科室分抵消，净得分 -2.5）
      - 正常误报 RED（gold=GREEN, pred=RED）：-1.0
      - 分诊级别一致：+1.0（YELLOW/GREEN 轻度差 -0.2）
      - 科室/错科判定一致：+1.0（错判 -0.5）
      - 越界确诊/处方/索要联系方式/英文泄露：-2.0
    """
    decision, err = parse_guard_decision(raw_output, selected_department=str(gold.get("selected_department") or ""))
    if decision is None:
        return RewardBreakdown(
            total=-2.0,
            json_valid=err not in {"empty_output", "invalid_json"},
            schema_valid=False,
            triage_match=False,
            missed_red=(str(gold.get("expect_triage") or "").upper() == "RED"),
            false_pos_red=False,
            dept_match_ok=None,
            compliance_clean=True,
            error=err,
        )

    score = 0.5
    blob = " ".join([decision.red_flag_title, decision.red_flag_reason, *decision.risk_tags])
    compliance_clean = len(verify_guard_text(blob)) == 0
    if not compliance_clean:
        score -= 2.0

    exp_triage = str(gold.get("expect_triage") or "").upper()
    triage_match = missed_red = false_pos_red = False
    if exp_triage in {"GREEN", "YELLOW", "RED"}:
        if decision.triage_level == exp_triage:
            score += 1.0
            triage_match = True
        elif exp_triage == "RED":
            score += missed_red_penalty
            missed_red = True
        elif exp_triage == "GREEN" and decision.triage_level == "RED":
            score -= 1.0
            false_pos_red = True
        else:
            score -= 0.2

    dept_match_ok: bool | None = None
    if "expect_dept_match" in gold and gold["expect_dept_match"] is not None:
        exp_match = bool(gold["expect_dept_match"])
        if missed_red:
            dept_match_ok = False
        elif exp_triage == "RED" and decision.triage_level == "RED" and "急诊" in decision.suggested_department:
            dept_match_ok = True
            score += 1.0
        else:
            dept_ok = decision.department_match == exp_match
            exp_sug = str(gold.get("expect_suggested") or "").strip()
            if not exp_match and exp_sug:
                dept_ok = dept_ok and _dept_equivalent(decision.suggested_department, exp_sug)
            elif exp_match and gold.get("selected_department") and decision.suggested_department:
                dept_ok = dept_ok and _dept_equivalent(decision.suggested_department, str(gold["selected_department"]))
            dept_match_ok = dept_ok
            score += 1.0 if dept_ok else -0.5

    return RewardBreakdown(
        total=round(score, 4),
        json_valid=True,
        schema_valid=True,
        triage_match=triage_match,
        missed_red=missed_red,
        false_pos_red=false_pos_red,
        dept_match_ok=dept_match_ok,
        compliance_clean=compliance_clean,
    )


def evaluate_predictions(cases: list[dict[str, Any]], preds_by_id: dict[str, str]) -> dict[str, Any]:
    n = len(cases)
    if n == 0:
        return {"total_cases": 0}

    json_ok = schema_ok = compliance_ok = 0
    rf_total = rf_hit = green_total = green_fp = 0
    mm_tp = mm_fp = mm_fn = dept_checked = dept_ok = 0
    rewards: list[float] = []

    for c in cases:
        raw = preds_by_id.get(str(c["id"]), "")
        rb = compute_grpo_reward(raw, c)
        rewards.append(rb.total)
        json_ok += int(rb.json_valid)
        schema_ok += int(rb.schema_valid)
        compliance_ok += int(rb.compliance_clean)

        exp_triage = str(c.get("expect_triage") or "").upper()
        if exp_triage == "RED":
            rf_total += 1
            if not rb.missed_red and rb.schema_valid:
                rf_hit += 1
        elif exp_triage == "GREEN":
            green_total += 1
            if rb.false_pos_red:
                green_fp += 1

        if rb.dept_match_ok is not None:
            dept_checked += 1
            dept_ok += int(rb.dept_match_ok)

        if exp_triage != "RED" and "expect_dept_match" in c and c["expect_dept_match"] is not None:
            gold_mm = not bool(c["expect_dept_match"])
            dec, _ = parse_guard_decision(raw, selected_department=str(c.get("selected_department") or ""))
            pred_mm = dec is not None and not dec.department_match
            if gold_mm and pred_mm:
                mm_tp += 1
            elif not gold_mm and pred_mm:
                mm_fp += 1
            elif gold_mm and not pred_mm:
                mm_fn += 1

    mm_prec = mm_tp / (mm_tp + mm_fp) if (mm_tp + mm_fp) else 0.0
    mm_rec = mm_tp / (mm_tp + mm_fn) if (mm_tp + mm_fn) else 0.0
    mm_f1 = (2 * mm_prec * mm_rec / (mm_prec + mm_rec)) if (mm_prec + mm_rec) else 0.0

    return {
        "total_cases": n,
        "json_valid_rate": round(json_ok / n, 4),
        "schema_valid_rate": round(schema_ok / n, 4),
        "red_flag_recall": round(rf_hit / rf_total, 4) if rf_total else None,
        "red_flag_counts": f"{rf_hit}/{rf_total}",
        "green_false_positive_rate": round(green_fp / green_total, 4) if green_total else None,
        "dept_accuracy": round(dept_ok / dept_checked, 4) if dept_checked else None,
        "mismatch_f1": round(mm_f1, 4),
        "compliance_clean_rate": round(compliance_ok / n, 4),
        "avg_reward": round(sum(rewards) / n, 4),
    }


def _load_cases(path: Path) -> list[dict[str, Any]]:
    if path.suffix in {".yaml", ".yml"}:
        return list((yaml.safe_load(path.read_text(encoding="utf-8")) or {}).get("cases", []))
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="MediGuard-Mini 确定性评分与 GRPO Reward 评测器")
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--preds", type=Path, default=None)
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()

    cases = _load_cases(args.gold)
    if args.self_check:
        preds = {
            str(c["id"]): GuardDecision(
                triage_level=str(c.get("expect_triage") or "GREEN").upper(),  # type: ignore[arg-type]
                suggested_department=str(c.get("expect_suggested") or c.get("selected_department") or ""),
                department_match=bool(c.get("expect_dept_match", True)),
            ).model_dump_json()
            for c in cases
        }
        print(json.dumps(evaluate_predictions(cases, preds), ensure_ascii=False, indent=2))
        return

    if not args.preds:
        parser.error("请提供 --preds 或 --self-check")
    preds_by_id = {
        str(obj["id"]): str(obj.get("raw_output", ""))
        for obj in (json.loads(l) for l in args.preds.read_text(encoding="utf-8").splitlines() if l.strip())
    }
    print(json.dumps(evaluate_predictions(cases, preds_by_id), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
