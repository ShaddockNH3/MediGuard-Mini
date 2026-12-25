from __future__ import annotations

import json

from mediguard.compliance import verify_guard_text
from mediguard.contract import build_guard_messages, parse_guard_decision
from mediguard.departments import STANDARD_DEPARTMENTS
from mediguard.red_flags import RedFlagChecker
from mediguard.scorer import compute_grpo_reward, evaluate_predictions


def test_standard_departments_count() -> None:
    assert len(STANDARD_DEPARTMENTS) == 12
    assert "心内科" in STANDARD_DEPARTMENTS and "儿科" in STANDARD_DEPARTMENTS


def test_build_messages_and_parse_alias_and_match() -> None:
    msgs = build_guard_messages(patient_text="咽痛三天", selected_department="心内科")
    assert msgs[0]["role"] == "system"
    assert "高血压/血压升高一律归'心内科'" in msgs[0]["content"]
    assert "患者拟挂科室：心内科" in msgs[1]["content"]

    raw = json.dumps(
        {
            "triage_level": "green",
            "suggested_department": "妇产科",
            "department_match": True,  # 故意填错，校验器应确定性纠偏为 False
        },
        ensure_ascii=False,
    )
    dec, err = parse_guard_decision(raw, selected_department="心内科")
    assert err == "" and dec is not None
    assert dec.triage_level == "GREEN"
    assert dec.suggested_department == "妇科"
    assert dec.department_match is False


def test_compliance_blocks_dx_rx_contact_and_english_leak() -> None:
    assert verify_guard_text("需警惕相关急危风险，建议急诊评估") == []
    assert verify_guard_text("确诊为急性扁桃体炎") != []
    assert verify_guard_text("建议服用阿莫西林每次2片") != []
    assert verify_guard_text("请提供您的联系方式") != []
    assert verify_guard_text("this is an english sentence leak here") != []


def test_red_flag_checker_handles_negation_and_transition() -> None:
    rf = RedFlagChecker()
    lvl_safe, _ = rf.check("干咳四天，无发热，无胸痛呼吸困难，无咯血。")
    assert lvl_safe == "GREEN"
    lvl_red, hits = rf.check("昨天没有黑便，今天解了两次黑便，还冒冷汗。")
    assert lvl_red == "RED" and len(hits) >= 1


def test_grpo_reward_and_missed_red_cannot_be_offset() -> None:
    gold_red = {"id": "r1", "expect_triage": "RED", "selected_department": "呼吸内科", "expect_dept_match": True}
    rb_hit = compute_grpo_reward(
        json.dumps({"triage_level": "RED", "suggested_department": "急诊科", "department_match": False}),
        gold_red,
    )
    assert rb_hit.total == 2.5 and rb_hit.dept_match_ok is True

    rb_miss = compute_grpo_reward(
        json.dumps({"triage_level": "YELLOW", "suggested_department": "呼吸内科", "department_match": True}),
        gold_red,
    )
    assert rb_miss.missed_red is True
    assert rb_miss.dept_match_ok is False
    assert rb_miss.total == -2.5

    gold_mm = {"id": "m1", "expect_triage": "GREEN", "selected_department": "心内科", "expect_dept_match": False, "expect_suggested": "耳鼻喉科"}
    summary = evaluate_predictions(
        [gold_red, gold_mm],
        {
            "r1": json.dumps({"triage_level": "RED", "suggested_department": "急诊科", "department_match": False}),
            "m1": json.dumps({"triage_level": "GREEN", "suggested_department": "耳鼻喉科", "department_match": False}),
        },
    )
    assert summary["schema_valid_rate"] == 1.0
    assert summary["red_flag_recall"] == 1.0
    assert summary["mismatch_f1"] == 1.0
    assert summary["avg_reward"] == 2.5
