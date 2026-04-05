"""
Router — Full pipeline orchestrator for the AI Decision Debate System.

Coordinates the execution of all agents in the correct order:
  question → Research Agent → Pro/Contra Debate Loop (3 rounds)
  → Evidence Verifier → Judge Agent → Final Decision
"""

from __future__ import annotations

from typing import Optional, Callable

from config import DEBATE_MAX_ROUNDS
from models import (
    ResearchInput,
    ProAgentOutput,
    ContraAgentOutput,
    DebateTranscript,
    EvidenceReport,
    JudgeDecision,
)
from models.debate_state import DebateState
from agents.research_agent import ResearchAgent
from pro_agent import ProAgent
from contra_agent import ContraAgent
from debate_loop import DebateLoop
from evidence_verifier import EvidenceVerifier
from judge_agent import JudgeAgent


class DebateRouter:
    """Orchestrates the full debate pipeline from question to verdict."""

    def __init__(
        self,
        research_agent: Optional[ResearchAgent] = None,
        pro_agent: Optional[ProAgent] = None,
        contra_agent: Optional[ContraAgent] = None,
        evidence_verifier: Optional[EvidenceVerifier] = None,
        judge_agent: Optional[JudgeAgent] = None,
        max_rounds: int = DEBATE_MAX_ROUNDS,
    ) -> None:
        self.research_agent = research_agent or ResearchAgent()
        self.pro_agent = pro_agent or ProAgent()
        self.contra_agent = contra_agent or ContraAgent()
        self.evidence_verifier = evidence_verifier or EvidenceVerifier()
        self.judge_agent = judge_agent or JudgeAgent()
        self.max_rounds = max_rounds

    def route(
        self,
        question: str,
        on_phase: Optional[Callable[[str], None]] = None,
        on_round: Optional[Callable[[int, ProAgentOutput, ContraAgentOutput], None]] = None,
    ) -> DebateState:
        """Run the full pipeline for a given question.

        Args:
            question: The user's question to debate.
            on_phase: Optional callback(phase_name) called at the start of each phase.
            on_round: Optional callback(round_num, pro_output, contra_output) for debate rounds.

        Returns:
            A DebateState containing all results from every pipeline stage.
        """
        state = DebateState(question=question.strip())

        if not state.question:
            return state

        # ── Phase 1: Research ────────────────────────────────────
        if on_phase:
            on_phase("research")

        state.research = self.research_agent.run(state.question)

        # ── Phase 2: Debate Loop ─────────────────────────────────
        if on_phase:
            on_phase("debate")

        debate = DebateLoop(
            pro_agent=self.pro_agent,
            contra_agent=self.contra_agent,
            max_rounds=self.max_rounds,
        )
        state.transcript = debate.run(
            research=state.research,
            on_round_complete=on_round,
        )

        # ── Phase 3: Evidence Verification ───────────────────────
        if on_phase:
            on_phase("evidence")

        state.evidence_report = self.evidence_verifier.run(state.transcript)

        # ── Phase 4: Judge Decision ──────────────────────────────
        if on_phase:
            on_phase("judge")

        state.judge_decision = self.judge_agent.run(
            question=state.question,
            transcript=state.transcript,
            evidence_report=state.evidence_report,
        )

        return state

    def __repr__(self) -> str:
        return f"DebateRouter(max_rounds={self.max_rounds})"
