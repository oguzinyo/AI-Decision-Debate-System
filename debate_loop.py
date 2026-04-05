"""
Debate Loop — Orchestrates multi-round debates between Pro and Contra agents.

Maintains an Argument Memory (chronological list of all debate entries),
runs configurable rounds, and produces a DebateTranscript.
"""

from __future__ import annotations

import json
from typing import Optional, Callable

from config import DEBATE_MAX_ROUNDS
from models import (
    ResearchInput,
    ProAgentOutput,
    ContraAgentOutput,
    DebateEntry,
    DebateRound,
    DebateTranscript,
)
from pro_agent import ProAgent
from contra_agent import ContraAgent


class DebateLoop:
    """Orchestrates a multi-round debate between a Pro Agent and a Contra Agent.

    In each round:
        1. Pro Agent presents (or defends) arguments, aware of all prior history.
        2. Contra Agent critiques those arguments, also aware of all prior history.

    All entries are appended to a shared Argument Memory so subsequent
    rounds can reference and build upon earlier exchanges.
    """

    def __init__(
        self,
        pro_agent: ProAgent,
        contra_agent: ContraAgent,
        max_rounds: int = DEBATE_MAX_ROUNDS,
    ) -> None:
        self.pro_agent = pro_agent
        self.contra_agent = contra_agent
        self.max_rounds = max_rounds

        # ── Argument Memory ──────────────────────────────────────
        self.memory: list[DebateEntry] = []
        self._rounds: list[DebateRound] = []

    # ── Main Debate Loop ─────────────────────────────────────────
    def run(
        self,
        research: ResearchInput,
        on_round_complete: Optional[Callable] = None,
    ) -> DebateTranscript:
        """Execute the full debate loop.

        Args:
            research: Validated ResearchInput from the Research Agent.
            on_round_complete: Optional callback (round_number, pro_output, contra_output).

        Returns:
            A DebateTranscript containing the complete debate history.
        """
        for round_num in range(1, self.max_rounds + 1):
            # ── Pro Agent's turn ─────────────────────────────────
            history_for_pro = list(self.memory) if self.memory else None

            pro_output: ProAgentOutput = self.pro_agent.run(
                research=research,
                debate_history=history_for_pro,
            )

            pro_entry = DebateEntry(
                agent="PRO",
                round_number=round_num,
                content=pro_output.model_dump(),
            )
            self.memory.append(pro_entry)

            # ── Contra Agent's turn ──────────────────────────────
            history_for_contra = list(self.memory)

            contra_output: ContraAgentOutput = self.contra_agent.run(
                research=research,
                pro_output=pro_output,
                debate_history=history_for_contra,
            )

            contra_entry = DebateEntry(
                agent="CONTRA",
                round_number=round_num,
                content=contra_output.model_dump(),
            )
            self.memory.append(contra_entry)

            # ── Record the round ─────────────────────────────────
            debate_round = DebateRound(
                round_number=round_num,
                pro_entry=pro_entry,
                contra_entry=contra_entry,
            )
            self._rounds.append(debate_round)

            # ── Optional callback ────────────────────────────────
            if on_round_complete:
                on_round_complete(round_num, pro_output, contra_output)

        return self.get_transcript(research.topic_summary)

    # ── Transcript Builder ───────────────────────────────────────
    def get_transcript(self, topic: str) -> DebateTranscript:
        """Build a DebateTranscript from the current memory state."""
        return DebateTranscript(
            topic=topic,
            total_rounds=len(self._rounds),
            rounds=self._rounds,
            full_history=list(self.memory),
        )

    # ── JSON Export ──────────────────────────────────────────────
    def export_json(self, topic: str, indent: int = 2) -> str:
        """Export the full debate transcript as a formatted JSON string."""
        transcript = self.get_transcript(topic)
        return transcript.model_dump_json(indent=indent)

    # ── State Inspection ─────────────────────────────────────────
    @property
    def current_round(self) -> int:
        return len(self._rounds)

    @property
    def history_size(self) -> int:
        return len(self.memory)

    def reset(self) -> None:
        """Clear the Argument Memory and round history."""
        self.memory.clear()
        self._rounds.clear()

    def __repr__(self) -> str:
        return (
            f"DebateLoop(max_rounds={self.max_rounds}, "
            f"completed={self.current_round}, "
            f"memory_size={self.history_size})"
        )
