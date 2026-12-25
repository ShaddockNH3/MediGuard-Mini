from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import yaml

TriageLevel = Literal["GREEN", "YELLOW", "RED"]
_DEFAULT_RULES_PATH = Path(__file__).resolve().parent / "rules" / "red_flags.yaml"
_NEGATION_CLAUSE_RE = re.compile(
    r"(无明显|无|没有|没出|也没|没|否认|未见|未伴|不伴|并未|未|不怎么)(?![^，。；,.;!?！？]*(?:但|却|可是|不过|然而|反而))"
)
_NON_SYMPTOM_NEG_RE = re.compile(r"(没有|没|未)(缓解|好转|改善|退烧|止住|减轻|吃药|吃过药)")
_TEMPORAL_NEG_RE = re.compile(r"(昨天|之前|以前|平时|前几天)(?:都)?(?:无|没有|没|未)")
_FEVER_DURATION_RE = re.compile(r"(?:发热|发烧|高热|低热|烧了?).{0,6}(?:[3-9]|1\d|[三四五六七八九十])天")


@dataclass(slots=True)
class RedFlagHit:
    rule_id: str
    level: TriageLevel
    title: str
    description: str = ""
    department: str = "急诊科"


def _keyword_present_positive(text: str, kw: str) -> bool:
    start = 0
    while True:
        idx = text.find(kw, start)
        if idx == -1:
            return False
        clause_start = max(0, idx - 12)
        clause = re.split(r"[，。；、,.;!?！？]", text[clause_start:idx])[-1]
        clause_clean = _NON_SYMPTOM_NEG_RE.sub("", clause)
        clause_clean = _TEMPORAL_NEG_RE.sub("", clause_clean)
        if not _NEGATION_CLAUSE_RE.search(clause_clean):
            return True
        start = idx + len(kw)


class RedFlagChecker:
    """L1 确定性急危规则检查器（0ms，零模型依赖，支持中文否定与转折）。"""

    def __init__(self, rules_path: Path | None = None) -> None:
        self.rules_path = rules_path or _DEFAULT_RULES_PATH
        raw = yaml.safe_load(self.rules_path.read_text(encoding="utf-8")) or {}
        self.red_rules: list[dict[str, Any]] = raw.get("rules", [])
        self.yellow_rules: list[dict[str, Any]] = raw.get("yellow_rules", [])

    def check(self, text: str) -> tuple[TriageLevel, list[RedFlagHit]]:
        normalized = text.replace(" ", "").replace("\n", "")
        hits: list[RedFlagHit] = []

        for rule in self.red_rules:
            matched = any(
                group.get("all_of")
                and all(any(_keyword_present_positive(normalized, str(kw)) for kw in kw_set) for kw_set in group["all_of"])
                for group in rule.get("any_groups", [])
            )
            if matched:
                hits.append(
                    RedFlagHit(
                        rule_id=str(rule["id"]),
                        level="RED",
                        department=str(rule.get("department", "急诊科")),
                        title=str(rule["title"]),
                        description=str(rule.get("description", "")),
                    )
                )

        if hits:
            return "RED", hits

        for rule in self.yellow_rules:
            if any(_keyword_present_positive(normalized, str(kw)) for kw in rule.get("keywords", [])):
                hits.append(RedFlagHit(rule_id=str(rule["id"]), level="YELLOW", title=str(rule["title"]), description=str(rule["title"])))

        if not hits:
            for clause in re.split(r"[，。；、,.;!?！？\s]+", normalized):
                if not clause:
                    continue
                m = _FEVER_DURATION_RE.search(clause)
                if m:
                    prefix = _NON_SYMPTOM_NEG_RE.sub("", clause[max(0, m.start() - 6) : m.start()])
                    prefix = _TEMPORAL_NEG_RE.sub("", prefix)
                    if not _NEGATION_CLAUSE_RE.search(prefix):
                        hits.append(RedFlagHit(rule_id="yw_persistent_fever_dyn", level="YELLOW", title="持续发热超过 3 天", description="建议优先关注并复测体温。"))
                        break

        if hits:
            return "YELLOW", hits
        return "GREEN", []
