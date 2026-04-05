"""
Pydantic data models for the AI Decision Debate System.

Defines structured input/output schemas used across all debate agents,
evidence verification, argument scoring, and final judgement.
"""

from pydantic import BaseModel, Field


# ──────────────────────────────────────────────
# Research Agent Output
# ──────────────────────────────────────────────
class ResearchInput(BaseModel):
    """Data produced by the Research Agent and consumed by debate agents."""

    topic_summary: str = Field(
        ...,
        description="Concise summary of the topic under debate.",
    )
    facts: list[str] = Field(
        ...,
        min_length=1,
        description="Relevant facts / evidence gathered by the Research Agent.",
    )


# ──────────────────────────────────────────────
# Pro Agent Output
# ──────────────────────────────────────────────
class Argument(BaseModel):
    """A single structured argument in favor of the topic."""

    title: str = Field(..., description="Short descriptive headline for the argument.")
    explanation: str = Field(..., description="Detailed reasoning that supports the argument.")
    supporting_facts: list[str] = Field(
        default_factory=list,
        description="Facts from the research input that back this argument.",
    )


class ProAgentOutput(BaseModel):
    """Structured output produced by the Pro Agent."""

    stance: str = Field(default="PRO", description="Always 'PRO'.")
    arguments: list[Argument] = Field(
        ...,
        min_length=3,
        description="Structured arguments in favor of the topic (minimum 3).",
    )
    summary: str = Field(..., description="Brief concluding statement summarising the pro position.")


# ──────────────────────────────────────────────
# Contra Agent Output
# ──────────────────────────────────────────────
class CounterArgument(BaseModel):
    """A structured counter-argument that challenges a specific pro argument."""

    target_argument: str = Field(..., description="Title of the pro argument being challenged.")
    criticism: str = Field(..., description="Detailed critique of the pro argument.")
    evidence: list[str] = Field(
        default_factory=list,
        description="Supporting evidence that backs this criticism.",
    )


class Risk(BaseModel):
    """An independent risk or concern related to the topic."""

    title: str = Field(..., description="Short descriptive headline for the risk.")
    description: str = Field(..., description="Detailed explanation of the risk and its impact.")
    severity: str = Field(
        ...,
        description="Risk severity level: 'LOW', 'MEDIUM', or 'HIGH'.",
        pattern=r"^(LOW|MEDIUM|HIGH)$",
    )


class ContraAgentOutput(BaseModel):
    """Structured output produced by the Contra Agent."""

    stance: str = Field(default="CONTRA", description="Always 'CONTRA'.")
    counter_arguments: list[CounterArgument] = Field(
        ...,
        min_length=3,
        description="Critiques targeting specific pro arguments (minimum 3).",
    )
    risks: list[Risk] = Field(
        ...,
        min_length=2,
        description="Independent risks and concerns about the topic (minimum 2).",
    )
    summary: str = Field(..., description="Brief concluding statement summarising the contra position.")


# ──────────────────────────────────────────────
# Debate Loop Models (Memory & Transcript)
# ──────────────────────────────────────────────
class DebateEntry(BaseModel):
    """A single turn in the debate — one agent's contribution in one round."""

    agent: str = Field(..., description="Agent identifier: 'PRO' or 'CONTRA'.", pattern=r"^(PRO|CONTRA)$")
    round_number: int = Field(..., ge=1, description="Debate round number (1-indexed).")
    content: dict = Field(..., description="The agent's full structured output as a dictionary.")


class DebateRound(BaseModel):
    """A complete debate round containing both the pro and contra entries."""

    round_number: int = Field(..., ge=1, description="Round number (1-indexed).")
    pro_entry: DebateEntry = Field(..., description="Pro Agent's entry for this round.")
    contra_entry: DebateEntry = Field(..., description="Contra Agent's entry for this round.")


class DebateTranscript(BaseModel):
    """The complete debate transcript."""

    topic: str = Field(..., description="The topic under debate.")
    total_rounds: int = Field(..., ge=1, description="Total number of rounds completed.")
    rounds: list[DebateRound] = Field(..., description="Ordered list of debate rounds.")
    full_history: list[DebateEntry] = Field(..., description="Flat chronological list of all debate entries.")


# ──────────────────────────────────────────────
# Evidence Verifier Models
# ──────────────────────────────────────────────
class EvidenceClaim(BaseModel):
    """A single claim verification result."""

    claim: str = Field(..., description="The claim that was verified.")
    evidence_source: str = Field(..., description="Source type of the evidence backing this claim.")
    confidence: str = Field(
        ...,
        description="Confidence level: 'High', 'Medium', or 'Low'.",
        pattern=r"^(High|Medium|Low)$",
    )


class EvidenceReport(BaseModel):
    """Complete evidence verification report for a debate."""

    verified_claims: list[EvidenceClaim] = Field(
        ...,
        description="List of all verified claims from the debate.",
    )


# ──────────────────────────────────────────────
# Debate Scoring Models
# ──────────────────────────────────────────────
class ArgumentScore(BaseModel):
    """Score for a single argument across three criteria."""

    logical_consistency: int = Field(..., ge=1, le=10, description="1-10 logical consistency score.")
    evidence_quality: int = Field(..., ge=1, le=10, description="1-10 evidence quality score.")
    argument_strength: int = Field(..., ge=1, le=10, description="1-10 argument strength score.")


class ScoredArgument(BaseModel):
    """An argument paired with its quality score."""

    argument_text: str = Field(..., description="The argument being scored.")
    score: ArgumentScore = Field(..., description="The quality scores for this argument.")


# ──────────────────────────────────────────────
# Judge Agent Output
# ──────────────────────────────────────────────
class JudgeDecision(BaseModel):
    """Final verdict produced by the Judge Agent."""

    final_decision: str = Field(..., description="Overall summary and conclusion of the debate.")
    recommendation: str = Field(
        ...,
        description="Recommendation: 'Destekle', 'Reddet', or 'Belirsiz'.",
        pattern=r"^(Destekle|Reddet|Belirsiz)$",
    )
    reasoning: list[str] = Field(
        ...,
        min_length=3,
        description="At least three reasoning points justifying the decision.",
    )
    confidence_score: int = Field(..., ge=0, le=100, description="Overall confidence score (0-100).")
    pro_scores: list[ScoredArgument] = Field(
        default_factory=list,
        description="Scored pro arguments.",
    )
    contra_scores: list[ScoredArgument] = Field(
        default_factory=list,
        description="Scored contra arguments.",
    )
