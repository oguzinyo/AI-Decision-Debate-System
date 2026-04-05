"""
Pro Agent — Advocates the positive side of a topic in the AI Decision Debate System.

Receives structured research data, optionally receives debate history,
constructs a prompt and calls the LLM to produce validated pro arguments.
"""

from __future__ import annotations

from json_repair import parse_llm_json
from typing import Optional

from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage

from config import OLLAMA_MODELS, OLLAMA_BASE_URL, LLM_TEMPERATURE
from models import ResearchInput, ProAgentOutput, DebateEntry
from prompts import PRO_AGENT_SYSTEM_PROMPT


class ProAgent:
    """Agent that generates structured arguments **in favor of** a given topic."""

    def __init__(
        self,
        model_name: Optional[str] = None,
        temperature: float = LLM_TEMPERATURE,
        base_url: str = OLLAMA_BASE_URL,
    ) -> None:
        self.model_name = model_name or OLLAMA_MODELS["pro"]
        self.temperature = temperature
        self.llm = ChatOllama(
            model=self.model_name,
            temperature=self.temperature,
            base_url=base_url,
            format="json",
        )

    # ── History Formatting ────────────────────────────────────────
    @staticmethod
    def _format_history(debate_history: list[DebateEntry]) -> str:
        """Format previous debate entries into a readable text block."""
        if not debate_history:
            return ""

        sections: list[str] = []
        for entry in debate_history:
            content = entry.content
            agent_label = "🟢 PRO Agent" if entry.agent == "PRO" else "🔴 CONTRA Agent"
            header = f"### Round {entry.round_number} — {agent_label}"

            if entry.agent == "PRO":
                args_text = ""
                for arg in content.get("arguments", []):
                    args_text += f"  - **{arg['title']}**: {arg['explanation']}\n"
                body = f"{args_text}  Summary: {content.get('summary', '')}"
            else:
                ca_text = ""
                for ca in content.get("counter_arguments", []):
                    ca_text += f"  - **[targets: {ca['target_argument']}]**: {ca['criticism']}\n"
                risk_text = ""
                for r in content.get("risks", []):
                    risk_text += f"  - **[{r['severity']}] {r['title']}**: {r['description']}\n"
                body = (
                    f"**Counter-Arguments:**\n{ca_text}"
                    f"**Risks:**\n{risk_text}"
                    f"  Summary: {content.get('summary', '')}"
                )

            sections.append(f"{header}\n{body}")

        return "\n\n".join(sections)

    # ── Prompt Construction ───────────────────────────────────────
    @staticmethod
    def build_prompt(
        research: ResearchInput,
        debate_history: Optional[list[DebateEntry]] = None,
    ) -> list:
        """Build the message list to send to the LLM."""
        facts_text = "\n".join(
            f"  - Fact {i}: {fact}" for i, fact in enumerate(research.facts, 1)
        )

        human_content = f"## Topic\n{research.topic_summary}\n\n## Research Facts\n{facts_text}\n\n"

        if debate_history:
            history_text = ProAgent._format_history(debate_history)
            human_content += (
                f"## Previous Debate History\n{history_text}\n\n"
                "IMPORTANT: The Contra Agent has criticized your previous arguments. "
                "You MUST now:\n"
                "1. Defend your previous arguments against the criticisms raised.\n"
                "2. Present NEW, STRONGER pro arguments that address the weaknesses identified.\n"
                "3. Directly reference and rebut specific counter-arguments from previous rounds.\n\n"
            )

        human_content += (
            "Based on the topic, facts, and any previous debate history above, "
            "generate your PRO arguments in the specified JSON format. "
            "Write ALL content in Turkish."
        )

        return [
            SystemMessage(content=PRO_AGENT_SYSTEM_PROMPT),
            HumanMessage(content=human_content),
        ]

    # ── Main Execution ────────────────────────────────────────────
    def run(
        self,
        research: ResearchInput,
        debate_history: Optional[list[DebateEntry]] = None,
    ) -> ProAgentOutput:
        """Execute the Pro Agent pipeline."""
        messages = self.build_prompt(research, debate_history)
        response = self.llm.invoke(messages)

        try:
            raw_json = parse_llm_json(response.content)
        except ValueError as exc:
            raise ValueError(
                f"LLM response is not valid JSON:\n{response.content}"
            ) from exc

        try:
            output = ProAgentOutput.model_validate(raw_json)
        except Exception as exc:
            raise ValueError(
                f"LLM JSON does not match ProAgentOutput schema:\n{raw_json}"
            ) from exc

        return output

    def __repr__(self) -> str:
        return f"ProAgent(model={self.model_name!r}, temperature={self.temperature})"
