"""Unified Guardrail Service combining Prompt-Injection blocking and PII redaction."""

from __future__ import annotations

from dataclasses import dataclass, field

from agentic_rag.guardrails.injection import PromptInjectionDetector
from agentic_rag.guardrails.pii import PIIRedactor


@dataclass
class InputGuardrailOutcome:
    allowed: bool
    sanitized_text: str
    block_reason: str | None = None
    pii_detections: list[str] = field(default_factory=list)
    injection_rules: list[str] = field(default_factory=list)


class GuardrailService:
    """Executes input/output safety gates around the LangGraph workflow."""

    def __init__(
        self,
        *,
        pii_redactor: PIIRedactor | None = None,
        injection_detector: PromptInjectionDetector | None = None,
    ) -> None:
        self.pii_redactor = pii_redactor or PIIRedactor()
        self.injection_detector = injection_detector or PromptInjectionDetector()

    def inspect_input(self, text: str) -> InputGuardrailOutcome:
        """Block prompt injections and redact PII before query routing or LLM invocation."""
        inj = self.injection_detector.scan(text)
        if not inj.is_safe:
            return InputGuardrailOutcome(
                allowed=False,
                sanitized_text="",
                block_reason=(
                    f"Blocked potential prompt injection / unsafe instruction "
                    f"(rules: {', '.join(inj.matched_rules)})."
                ),
                injection_rules=inj.matched_rules,
            )

        pii = self.pii_redactor.redact(text)
        return InputGuardrailOutcome(
            allowed=True,
            sanitized_text=pii.sanitized_text,
            pii_detections=pii.detections,
        )

    def inspect_output(self, text: str) -> tuple[str, list[str]]:
        """Scrub any accidental PII/secret leakage from generated answers."""
        pii = self.pii_redactor.redact(text)
        return pii.sanitized_text, pii.detections
