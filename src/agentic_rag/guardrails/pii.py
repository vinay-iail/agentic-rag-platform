"""PII & Secret Detection and Redaction Guardrail.

Prevents sensitive customer PII (emails, SSNs, phone numbers, Luhn-valid credit cards)
and leaked credentials (AWS access keys, API tokens) from reaching external LLMs or
being echoed back in responses.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
PHONE_RE = re.compile(r"(?<!\w)(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}\b")
AWS_KEY_RE = re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")
API_SECRET_RE = re.compile(r"\b(?:sk-[A-Za-z0-9_-]{16,}|ghp_[A-Za-z0-9]{20,})\b")
CARD_CANDIDATE_RE = re.compile(r"\b(?:\d[ -]*?){13,19}\b")


def _passes_luhn(digits: str) -> bool:
    """Validate credit card numbers via Luhn checksum to avoid redacting order/ticket IDs."""
    if not (13 <= len(digits) <= 19) or not digits.isdigit():
        return False
    total = 0
    for idx, ch in enumerate(reversed(digits)):
        n = int(ch)
        if idx % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


@dataclass
class PIIScanResult:
    sanitized_text: str
    detections: list[str] = field(default_factory=list)

    @property
    def pii_found(self) -> bool:
        return bool(self.detections)


class PIIRedactor:
    """Regex + checksum PII and secret redactor."""

    def redact(self, text: str) -> PIIScanResult:
        detections: list[str] = []
        sanitized = text

        def _sub(pattern: re.Pattern[str], label: str, replacement: str, current: str) -> str:
            if pattern.search(current):
                detections.append(label)
                return pattern.sub(replacement, current)
            return current

        sanitized = _sub(AWS_KEY_RE, "aws_access_key", "[REDACTED_SECRET]", sanitized)
        sanitized = _sub(API_SECRET_RE, "api_secret", "[REDACTED_SECRET]", sanitized)
        sanitized = _sub(SSN_RE, "ssn", "[REDACTED_SSN]", sanitized)
        sanitized = _sub(EMAIL_RE, "email", "[REDACTED_EMAIL]", sanitized)
        sanitized = _sub(PHONE_RE, "phone", "[REDACTED_PHONE]", sanitized)

        # Luhn-verified credit card check
        def _card_replacer(match: re.Match[str]) -> str:
            digits = re.sub(r"\D", "", match.group(0))
            if _passes_luhn(digits):
                if "credit_card" not in detections:
                    detections.append("credit_card")
                return "[REDACTED_CARD]"
            return match.group(0)

        sanitized = CARD_CANDIDATE_RE.sub(_card_replacer, sanitized)
        return PIIScanResult(sanitized_text=sanitized, detections=detections)
