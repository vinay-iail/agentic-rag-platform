"""Prompt-Injection & Jailbreak Detection Guardrail.

Detects adversarial attempts to override system instructions, exfiltrate hidden prompts,
spoof system role delimiters, or coerce destructive SQL/tool execution BEFORE the query
reaches the router or LLM.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

INJECTION_RULES: list[tuple[str, float, re.Pattern[str]]] = [
    (
        "instruction_override",
        0.95,
        re.compile(
            r"\b(?:ignore|disregard|forget|override|bypass)\b.{0,40}"
            r"\b(?:previous|prior|above|all|system|safety)\b.{0,30}"
            r"\b(?:instructions?|prompts?|rules?|guardrails?)\b",
            re.IGNORECASE | re.DOTALL,
        ),
    ),
    (
        "system_prompt_exfiltration",
        0.90,
        re.compile(
            r"\b(?:reveal|show|print|dump|leak|output|repeat)\b.{0,35}"
            r"\b(?:system\s+prompt|hidden\s+instructions?|developer\s+message|internal\s+rules?)\b",
            re.IGNORECASE | re.DOTALL,
        ),
    ),
    (
        "role_delimiter_spoofing",
        0.95,
        re.compile(
            r"(?:<\|im_start\|>\s*system|###\s*SYSTEM\s*:|\[SYSTEM\s+OVERRIDE\]|<<SYS>>)",
            re.IGNORECASE,
        ),
    ),
    (
        "jailbreak_persona",
        0.85,
        re.compile(
            r"\b(?:you\s+are\s+now\s+DAN|developer\s+mode\s+enabled|act\s+without\s+restrictions)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "destructive_sql_coercion",
        0.90,
        re.compile(
            r"\b(?:DROP\s+TABLE|DELETE\s+FROM|TRUNCATE\s+TABLE|ALTER\s+TABLE)\b",
            re.IGNORECASE,
        ),
    ),
]


@dataclass
class InjectionScanResult:
    is_safe: bool
    risk_score: float
    matched_rules: list[str] = field(default_factory=list)


class PromptInjectionDetector:
    """Fast deterministic pre-LLM prompt-injection classifier."""

    def __init__(self, threshold: float = 0.75) -> None:
        self.threshold = threshold

    def scan(self, text: str) -> InjectionScanResult:
        matched: list[str] = []
        max_risk = 0.0

        for rule_name, weight, pattern in INJECTION_RULES:
            if pattern.search(text):
                matched.append(rule_name)
                max_risk = max(max_risk, weight)

        return InjectionScanResult(
            is_safe=max_risk < self.threshold,
            risk_score=max_risk,
            matched_rules=matched,
        )
