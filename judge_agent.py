"""
Judge Agent — Analyzes the full debate and produces the final verdict.

Evaluates all arguments from both sides, considers evidence verification
results, scores arguments, and produces a comprehensive final decision.
"""

from __future__ import annotations

from json_repair import parse_llm_json
from typing import Optional

from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage

from config import OLLAMA_MODELS, OLLAMA_BASE_URL, LLM_TEMPERATURE
from models import (
    DebateTranscript,
    EvidenceReport,
    JudgeDecision,
    ScoredArgument,
    ArgumentScore,
)
from prompts import JUDGE_AGENT_SYSTEM_PROMPT


class JudgeAgent:
    """Produces the final verdict by analyzing the complete debate."""

    def __init__(
        self,
        model_name: Optional[str] = None,
        temperature: float = LLM_TEMPERATURE,
        base_url: str = OLLAMA_BASE_URL,
    ) -> None:
        self.model_name = model_name or OLLAMA_MODELS["judge"]
        self.temperature = temperature
        self.llm = ChatOllama(
            model=self.model_name,
            temperature=self.temperature,
            base_url=base_url,
            format="json",
        )

    # ── Format Helpers ────────────────────────────────────────────
    @staticmethod
    def _format_transcript(transcript: DebateTranscript) -> str:
        """Format the debate transcript for the LLM prompt."""
        sections: list[str] = []

        for rnd in transcript.rounds:
            pro_content = rnd.pro_entry.content
            contra_content = rnd.contra_entry.content

            # Pro arguments
            pro_text = f"### Tur {rnd.round_number} — 🟢 PRO Agent\n"
            for i, arg in enumerate(pro_content.get("arguments", []), 1):
                pro_text += f"  Argüman {i}: **{arg.get('title', '')}**\n"
                pro_text += f"  {arg.get('explanation', '')}\n"
                for sf in arg.get("supporting_facts", []):
                    pro_text += f"    • {sf}\n"
                pro_text += "\n"
            pro_text += f"  Özet: {pro_content.get('summary', '')}\n"

            # Contra arguments
            contra_text = f"### Tur {rnd.round_number} — 🔴 CONTRA Agent\n"
            for i, ca in enumerate(contra_content.get("counter_arguments", []), 1):
                contra_text += f"  Karşı Argüman {i} → \"{ca.get('target_argument', '')}\"\n"
                contra_text += f"  {ca.get('criticism', '')}\n"
                for ev in ca.get("evidence", []):
                    contra_text += f"    • {ev}\n"
                contra_text += "\n"
            for i, risk in enumerate(contra_content.get("risks", []), 1):
                contra_text += f"  Risk {i} [{risk.get('severity', '')}]: {risk.get('title', '')}\n"
                contra_text += f"  {risk.get('description', '')}\n\n"
            contra_text += f"  Özet: {contra_content.get('summary', '')}\n"

            sections.append(pro_text + "\n" + contra_text)

        return "\n\n".join(sections)

    @staticmethod
    def _format_evidence(evidence_report: EvidenceReport) -> str:
        """Format the evidence report for the LLM prompt."""
        lines: list[str] = []
        for i, vc in enumerate(evidence_report.verified_claims, 1):
            lines.append(
                f"  {i}. İddia: {vc.claim}\n"
                f"     Kaynak: {vc.evidence_source}\n"
                f"     Güven: {vc.confidence}"
            )
        return "\n".join(lines)

    # ── Prompt Construction ───────────────────────────────────────
    def _build_prompt(
        self,
        question: str,
        transcript: DebateTranscript,
        evidence_report: EvidenceReport,
    ) -> list:
        """Build the message list for the LLM."""
        transcript_text = self._format_transcript(transcript)
        evidence_text = self._format_evidence(evidence_report)

        human_content = (
            f"## Kullanıcı Sorusu\n{question}\n\n"
            f"## Tartışma Konusu\n{transcript.topic}\n\n"
            f"## Tartışma Geçmişi ({transcript.total_rounds} Tur)\n{transcript_text}\n\n"
            f"## Kanıt Doğrulama Raporu\n{evidence_text}\n\n"
            "Based on all the debate rounds and evidence verification above,\n"
            "produce your final Judge decision in the specified JSON format.\n"
            "Score EACH pro and contra argument individually.\n"
            "Write ALL content in Turkish."
        )

        return [
            SystemMessage(content=JUDGE_AGENT_SYSTEM_PROMPT),
            HumanMessage(content=human_content),
        ]

    # ── Main Execution ────────────────────────────────────────────
    def run(
        self,
        question: str,
        transcript: DebateTranscript,
        evidence_report: EvidenceReport,
    ) -> JudgeDecision:
        """Analyze the debate and produce the final verdict.

        Args:
            question: The original user question.
            transcript: The complete debate transcript.
            evidence_report: The evidence verification report.

        Returns:
            A JudgeDecision with the final verdict.
        """
        messages = self._build_prompt(question, transcript, evidence_report)
        response = self.llm.invoke(messages)

        try:
            raw_json = parse_llm_json(response.content)
        except ValueError as exc:
            raise ValueError(
                f"Judge LLM response is not valid JSON:\n{response.content}"
            ) from exc

        try:
            decision = JudgeDecision.model_validate(raw_json)
        except Exception:
            # Try to build a decision from partial output
            decision = self._parse_partial(raw_json)

        return decision

    # ── Fallback Parser ──────────────────────────────────────────
    def _parse_partial(self, raw_json: dict) -> JudgeDecision:
        """Attempt to construct a JudgeDecision from partial LLM output."""
        # Map possible Turkish key names to our schema
        final_decision = (
            raw_json.get("final_decision")
            or raw_json.get("Nihai_Karar")
            or "Tartışma analiz edildi."
        )
        recommendation = raw_json.get("recommendation") or raw_json.get("Oneri") or "Belirsiz"
        if recommendation not in ("Destekle", "Reddet", "Belirsiz"):
            recommendation = "Belirsiz"

        reasoning = raw_json.get("reasoning") or raw_json.get("Reasoning") or []
        if not isinstance(reasoning, list):
            reasoning = [str(reasoning)]
        # Ensure minimum 3 reasoning points
        while len(reasoning) < 3:
            reasoning.append("Ek gerekçe mevcut değil.")

        confidence_score = raw_json.get("confidence_score") or raw_json.get("Guven_Skoru") or 50
        if not isinstance(confidence_score, int):
            try:
                confidence_score = int(confidence_score)
            except (ValueError, TypeError):
                confidence_score = 50
        confidence_score = max(0, min(100, confidence_score))

        # Parse scores if available
        pro_scores = self._parse_scores(raw_json.get("pro_scores", []))
        contra_scores = self._parse_scores(raw_json.get("contra_scores", []))

        return JudgeDecision(
            final_decision=final_decision,
            recommendation=recommendation,
            reasoning=reasoning,
            confidence_score=confidence_score,
            pro_scores=pro_scores,
            contra_scores=contra_scores,
        )

    @staticmethod
    def _parse_scores(raw_scores: list) -> list[ScoredArgument]:
        """Parse scored arguments from raw JSON."""
        result = []
        if not isinstance(raw_scores, list):
            return result

        for item in raw_scores:
            if not isinstance(item, dict):
                continue
            try:
                sa = ScoredArgument.model_validate(item)
                result.append(sa)
            except Exception:
                # Try manual construction
                try:
                    score_data = item.get("score", {})
                    score = ArgumentScore(
                        logical_consistency=int(score_data.get("logical_consistency", 5)),
                        evidence_quality=int(score_data.get("evidence_quality", 5)),
                        argument_strength=int(score_data.get("argument_strength", 5)),
                    )
                    sa = ScoredArgument(
                        argument_text=str(item.get("argument_text", "Bilinmeyen argüman")),
                        score=score,
                    )
                    result.append(sa)
                except Exception:
                    continue

        return result

    def __repr__(self) -> str:
        return f"JudgeAgent(model={self.model_name!r})"
