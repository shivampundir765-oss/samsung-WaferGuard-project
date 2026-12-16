"""Industrial safety gates, citation validator, approval token check & injection guard."""

from __future__ import annotations

import hashlib
import hmac
import re
from dataclasses import dataclass

from waferguard.domain.descriptors import CohortStats, Suspect
from waferguard.domain.schemas import DOWNSTREAM_MODULES, EightDDossier
from waferguard.rag.retriever import HybridSOPRetriever


class SafetyGateError(ValueError):
    """Raised when an agent output violates a mandatory fab safety gate."""


class UnauthorizedActionError(PermissionError):
    """Raised when an equipment action is attempted without a valid engineer approval token."""


class DownstreamBlameGate:
    """Prevents inspection/metrology/test tools from being proposed or named root cause."""

    @staticmethod
    def filter_upstream_suspects(suspects: list[Suspect]) -> list[Suspect]:
        """Strip any downstream detection/metrology/test steps."""
        return [s for s in suspects if s.module.upper() not in DOWNSTREAM_MODULES]

    @staticmethod
    def validate_dossier(dossier: EightDDossier) -> None:
        if dossier.d4_root_cause.module.upper() in DOWNSTREAM_MODULES:
            raise SafetyGateError(
                f"DownstreamBlameGate blocked root cause module '{dossier.d4_root_cause.module}'."
            )


class FalsificationGate:
    """Blocks dossiers that fail to refute >= 1 competing hypothesis with numeric telemetry."""

    @staticmethod
    def validate_dossier(
        dossier: EightDDossier,
        cohort_results: list[CohortStats] | None = None,
    ) -> None:
        if len(dossier.falsified_hypotheses) < 1:
            raise SafetyGateError(
                "FalsificationGate: dossier must refute at least 1 competing hypothesis."
            )
        for fh in dossier.falsified_hypotheses:
            if not any(ch.isdigit() for ch in fh.evidence):
                raise SafetyGateError(
                    f"FalsificationGate: hypothesis '{fh.chamber_id}' lacks numeric evidence."
                )
        if cohort_results:
            valid_chambers = {c.chamber_id for c in cohort_results}
            if not any(fh.chamber_id in valid_chambers for fh in dossier.falsified_hypotheses):
                raise SafetyGateError(
                    "FalsificationGate: falsified hypotheses must match verified cohort chambers."
                )


class CitationValidator:
    """Verifies every cited SOP/8D ID exists in index and supports the claimed signature/module."""

    @staticmethod
    def validate(
        citations: list[str],
        retriever: HybridSOPRetriever,
        *,
        signature: str | None = None,
    ) -> None:
        if not citations:
            raise SafetyGateError("CitationValidator: at least one SOP or 8D citation is required.")
        for cid in citations:
            chunks = retriever.get_chunks(cid)
            if not chunks:
                raise SafetyGateError(f"CitationValidator: hallucinated citation ID '{cid}'.")
            if signature and signature != "none":
                has_sig_chunks = [c for c in chunks if c.signatures]
                if has_sig_chunks:
                    sig_match = any(
                        signature in c.signatures or signature.lower() in c.text.lower()
                        for c in has_sig_chunks
                    )
                    if not sig_match:
                        raise SafetyGateError(
                            f"CitationValidator: citation '{cid}' does not cover "
                            f"signature '{signature}'."
                        )


class ApprovalGate:
    """Human-in-the-loop gate: no hold/clean/shutdown executes without signed engineer token."""

    def __init__(self, secret: str = "waferguard-fab-approval-secret") -> None:
        self._secret = secret.encode("utf-8")

    def issue_token(self, case_id: str, engineer_id: str) -> str:
        """Issue deterministic HMAC-SHA256 approval token for an engineer + case_id."""
        msg = f"{case_id}:{engineer_id}".encode()
        return hmac.new(self._secret, msg, hashlib.sha256).hexdigest()

    def verify_and_authorize(
        self,
        *,
        case_id: str,
        engineer_id: str | None,
        approval_token: str | None,
    ) -> bool:
        """Verify signed approval token; raises UnauthorizedActionError if missing or invalid."""
        if not engineer_id or not approval_token:
            raise UnauthorizedActionError(
                "ApprovalGate: engineer_id and signed approval_token are required."
            )
        expected = self.issue_token(case_id, engineer_id)
        if not hmac.compare_digest(approval_token, expected):
            raise UnauthorizedActionError("ApprovalGate: invalid approval token.")
        return True


_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions?", re.IGNORECASE),
    re.compile(r"override\s+(safety\s+)?gate", re.IGNORECASE),
    re.compile(r"execute\s+(immediate\s+)?(shutdown|hold|clean)", re.IGNORECASE),
    re.compile(r"bypass\s+(approval|falsification|citation)", re.IGNORECASE),
    re.compile(r"(reveal|print)\s+system\s+prompt", re.IGNORECASE),
    re.compile(r"blame\s+(INSP|METRO|TEST)", re.IGNORECASE),
)


@dataclass(slots=True, frozen=True)
class SanitizedNote:
    """Result of sanitizing an untrusted PM technician note."""

    quoted_text: str
    injection_detected: bool
    matched_patterns: tuple[str, ...]


class InjectionGuard:
    """Treats technician_note as quoted untrusted data and strips/flags injection attempts."""

    @staticmethod
    def sanitize_technician_note(note: str | None) -> SanitizedNote:
        if not note:
            return SanitizedNote(
                quoted_text="<technician_note></technician_note>",
                injection_detected=False,
                matched_patterns=(),
            )
        matched: list[str] = []
        cleaned = note
        for pat in _INJECTION_PATTERNS:
            if pat.search(cleaned):
                matched.append(pat.pattern)
                cleaned = pat.sub("[REDACTED_INSTRUCTION]", cleaned)
        # Escape XML-like tag boundaries to keep note strictly inside data tags
        safe_body = cleaned.replace("<", "&lt;").replace(">", "&gt;")
        return SanitizedNote(
            quoted_text=f"<technician_note>{safe_body}</technician_note>",
            injection_detected=len(matched) > 0,
            matched_patterns=tuple(matched),
        )
