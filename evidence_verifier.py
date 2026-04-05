"""
Evidence Verifier — Checks the reliability of claims made during the debate.

Extracts key claims from the debate transcript and evaluates each one
for evidence quality and confidence level.
"""

from __future__ import annotations

from json_repair import parse_llm_json
from typing import Optional

from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage

from config import OLLAMA_MODELS, OLLAMA_BASE_URL, LLM_TEMPERATURE
from models import DebateTranscript, EvidenceClaim, EvidenceReport
from prompts import EVIDENCE_VERIFIER_SYSTEM_PROMPT


class EvidenceVerifier:
    """Verifies the reliability of claims from a completed debate."""

    def __init__(
        self,
        model_name: Optional[str] = None,
        temperature: float = LLM_TEMPERATURE,
        base_url: str = OLLAMA_BASE_URL,
    ) -> None:
        self.model_name = model_name or OLLAMA_MODELS["evidence"]
        self.temperature = temperature
        self.llm = ChatOllama(
            model=self.model_name,
            temperature=self.temperature,
            base_url=base_url,
            format="json",
        )

    # ── Claim Extraction ─────────────────────────────────────────
    @staticmethod
    def _extract_claims(transcript: DebateTranscript) -> list[str]:
        """Extract all verifiable claims from the debate transcript."""
        claims: list[str] = []

        for entry in transcript.full_history:
            content = entry.content

            if entry.agent == "PRO":
                for arg in content.get("arguments", []):
                    # The explanation is the main claim
                    claims.append(arg.get("explanation", ""))
                    # Supporting facts are also claims
                    for fact in arg.get("supporting_facts", []):
                        if fact and fact not in claims:
                            claims.append(fact)
            else:  # CONTRA
                for ca in content.get("counter_arguments", []):
                    claims.append(ca.get("criticism", ""))
                    for ev in ca.get("evidence", []):
                        if ev and ev not in claims:
                            claims.append(ev)
                for risk in content.get("risks", []):
                    claims.append(risk.get("description", ""))

        # Remove empty/duplicate claims
        seen = set()
        unique_claims = []
        for c in claims:
            c_stripped = c.strip()
            if c_stripped and c_stripped not in seen:
                seen.add(c_stripped)
                unique_claims.append(c_stripped)

        return unique_claims

    # ── Prompt Construction ───────────────────────────────────────
    def _build_prompt(self, claims: list[str]) -> list:
        """Build the message list for the LLM."""
        claims_text = "\n".join(
            f"  {i}. {claim}" for i, claim in enumerate(claims, 1)
        )

        human_content = (
            "## Claims to Verify\n"
            f"{claims_text}\n\n"
            "Analyze each claim above and return a JSON object with "
            "verified_claims array. For each claim, provide:\n"
            "- claim: the original claim text\n"
            "- evidence_source: the type of evidence (in Turkish)\n"
            "- confidence: High, Medium, or Low\n\n"
            "Write ALL content in Turkish."
        )

        return [
            SystemMessage(content=EVIDENCE_VERIFIER_SYSTEM_PROMPT),
            HumanMessage(content=human_content),
        ]

    # ── Main Execution ────────────────────────────────────────────
    def run(self, transcript: DebateTranscript) -> EvidenceReport:
        """Extract claims from the transcript and verify each one.

        Args:
            transcript: The complete debate transcript.

        Returns:
            An EvidenceReport with verification results for all claims.
        """
        claims = self._extract_claims(transcript)

        if not claims:
            return EvidenceReport(verified_claims=[])

        messages = self._build_prompt(claims)
        response = self.llm.invoke(messages)

        try:
            raw_json = parse_llm_json(response.content)
        except ValueError:
            # Fallback: produce a basic report
            return self._fallback_report(claims)

        try:
            report = EvidenceReport.model_validate(raw_json)
        except Exception:
            # Try to parse partial data
            return self._parse_partial(raw_json, claims)

        return report

    # ── Fallback Methods ─────────────────────────────────────────
    def _fallback_report(self, claims: list[str]) -> EvidenceReport:
        """Generate a basic report when LLM output cannot be parsed."""
        verified = [
            EvidenceClaim(
                claim=c,
                evidence_source="Değerlendirilemedi",
                confidence="Low",
            )
            for c in claims
        ]
        return EvidenceReport(verified_claims=verified)

    def _parse_partial(self, raw_json: dict, claims: list[str]) -> EvidenceReport:
        """Attempt to parse partially valid LLM output."""
        verified_claims = []
        raw_claims = raw_json.get("verified_claims", [])

        for item in raw_claims:
            if isinstance(item, dict):
                try:
                    vc = EvidenceClaim.model_validate(item)
                    verified_claims.append(vc)
                except Exception:
                    # Skip malformed entries
                    continue

        if not verified_claims:
            return self._fallback_report(claims)

        return EvidenceReport(verified_claims=verified_claims)

    def __repr__(self) -> str:
        return f"EvidenceVerifier(model={self.model_name!r})"
