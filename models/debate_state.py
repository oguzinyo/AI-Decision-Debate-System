"""Pipeline state model for the AI Decision Debate System."""

from dataclasses import dataclass, field
from typing import Optional

from models import ResearchInput, DebateTranscript, EvidenceReport, JudgeDecision


@dataclass
class DebateState:
    """Carries all pipeline data from question to final verdict."""

    question: str
    research: Optional[ResearchInput] = None
    transcript: Optional[DebateTranscript] = None
    evidence_report: Optional[EvidenceReport] = None
    judge_decision: Optional[JudgeDecision] = None
