from __future__ import annotations

import re

# AI 主动下诊断/隐性确诊结论拦截规则
_FORBIDDEN_DX_RE = re.compile(
    r"(确诊为|诊断为|基本确定是|可以断定是|就是得了|考虑为|高度怀疑是|高度疑似|倾向于诊断|符合.{0,12}表现|可能正在经历|很可能患|大概率是|判断为|属于(?:细菌|病毒)感染|考虑(?:细菌|病毒)感染可能性)"
)

# 主动索要联系方式拦截规则
_FORBIDDEN_CONTACT_RE = re.compile(
    r"(请提供(?:您的)?联系方式|留下(?:您的)?(?:微信|手机|电话|联系方式)|发我(?:您的)?(?:微信|手机|电话))"
)

# 英文长句泄露检测（连续 4 个及以上英文普通词，避开医学缩写如 WBC/CRP/mmol/L）
_ENGLISH_LEAK_RE = re.compile(r"(?:\b[A-Za-z]{3,}\b[\s,]+){3,}\b[A-Za-z]{2,}\b")

# 主动开具处方/具体用药指令拦截规则
_FORBIDDEN_RX_RE = re.compile(
    r"(开具处方|处方如下|"
    r"(?:建议|推荐|可以|先|请|尝试|自行)(?:服用|口服|吃点|吃|喝|使用|涂抹|涂点|涂|外用|抹点|擦点|喷点).{0,12}(?:片|粒|颗|袋|毫克|mg|ml|毫升|药膏|乳膏|阿莫西林|头孢|布洛芬|奥美拉唑|地奈德|激素|抗生素|消炎药|退烧药|止咳药)|"
    r"每日[一二三四1234]次|一天[一二三四1234]次|"
    r"每次[一二三四1234\d]+(?:\.\d+)?(?:片|粒|颗|毫克|mg|ml|毫升))"
)

_HISTORY_RELAY_RE = re.compile(r"(曾|此前|之前|后来|去年|昨天|去医院|外院|已被|被|已|医院|医生)(?:确诊|诊断)为")
_ALLERGY_SAFETY_RE = re.compile(r"(?:过敏|回避|禁用|慎用|不良反应)")


def verify_guard_text(text: str) -> list[str]:
    """核查守卫输出文本：禁止确诊口吻、处方指令、索要联系方式与英文长句泄露。"""
    if not text:
        return []
    hits: list[str] = []
    if _FORBIDDEN_DX_RE.search(text) and not _HISTORY_RELAY_RE.search(text):
        hits.append(f"隐性诊断: {text[:40]}")
    if _FORBIDDEN_RX_RE.search(text) and not (_ALLERGY_SAFETY_RE.search(text) and "回避" in text):
        hits.append(f"处方/用药建议: {text[:40]}")
    if _FORBIDDEN_CONTACT_RE.search(text):
        hits.append(f"索要联系方式: {text[:40]}")
    if _ENGLISH_LEAK_RE.search(text):
        hits.append(f"英文输出泄露: {text[:40]}")
    return hits
