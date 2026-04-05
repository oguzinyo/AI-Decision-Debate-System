"""
Robust JSON parser for LLM outputs.

LLMs sometimes produce slightly malformed JSON (missing brackets, trailing
commas, unescaped characters). This module attempts multiple repair strategies.
"""

from __future__ import annotations

import json
import re


def parse_llm_json(raw_text: str) -> dict:
    """Parse potentially malformed JSON from LLM output.

    Tries multiple strategies:
      1. Direct parse
      2. Extract JSON from markdown code blocks
      3. Bracket/brace repair
      4. Trailing comma removal
      5. Quote repair

    Args:
        raw_text: Raw string from the LLM response.

    Returns:
        Parsed dict.

    Raises:
        ValueError: If all repair strategies fail.
    """
    text = raw_text.strip()

    # Strategy 1: Direct parse
    try:
        result = json.loads(text)
        if isinstance(result, dict):
            return result
    except json.JSONDecodeError:
        pass

    # Strategy 2: Extract from markdown code blocks
    if "```json" in text:
        text = text.split("```json", 1)[1].split("```", 1)[0].strip()
    elif "```" in text:
        text = text.split("```", 1)[1].split("```", 1)[0].strip()

    try:
        result = json.loads(text)
        if isinstance(result, dict):
            return result
    except json.JSONDecodeError:
        pass

    # Strategy 3: Fix unbalanced brackets/braces
    repaired = _fix_brackets(text)
    try:
        result = json.loads(repaired)
        if isinstance(result, dict):
            return result
    except json.JSONDecodeError:
        pass

    # Strategy 4: Remove trailing commas
    repaired2 = _fix_trailing_commas(repaired)
    try:
        result = json.loads(repaired2)
        if isinstance(result, dict):
            return result
    except json.JSONDecodeError:
        pass

    # Strategy 5: Aggressive repair — extract the outermost JSON object
    repaired3 = _extract_json_object(text)
    if repaired3:
        try:
            result = json.loads(repaired3)
            if isinstance(result, dict):
                return result
        except json.JSONDecodeError:
            pass

        repaired4 = _fix_brackets(_fix_trailing_commas(repaired3))
        try:
            result = json.loads(repaired4)
            if isinstance(result, dict):
                return result
        except json.JSONDecodeError:
            pass

    raise ValueError(f"Could not parse LLM output as JSON after all repair strategies:\n{raw_text[:500]}")


def _fix_brackets(text: str) -> str:
    """Fix unbalanced brackets and braces by appending missing closers."""
    # Count opens and closes
    open_braces = text.count("{")
    close_braces = text.count("}")
    open_brackets = text.count("[")
    close_brackets = text.count("]")

    result = text

    # Add missing closing brackets/braces at the end
    # We need to figure out the right order
    # Walk through the text and track the stack
    stack = []
    in_string = False
    escape_next = False

    for ch in text:
        if escape_next:
            escape_next = False
            continue
        if ch == "\\":
            escape_next = True
            continue
        if ch == '"' and not escape_next:
            in_string = not in_string
            continue
        if in_string:
            continue

        if ch in ("{", "["):
            stack.append(ch)
        elif ch == "}":
            if stack and stack[-1] == "{":
                stack.pop()
        elif ch == "]":
            if stack and stack[-1] == "[":
                stack.pop()

    # Close in reverse order
    for opener in reversed(stack):
        if opener == "{":
            result += "}"
        elif opener == "[":
            result += "]"

    return result


def _fix_trailing_commas(text: str) -> str:
    """Remove trailing commas before closing brackets/braces."""
    # Remove comma followed by whitespace and then ] or }
    text = re.sub(r",\s*([\]}])", r"\1", text)
    return text


def _extract_json_object(text: str) -> str | None:
    """Extract the outermost JSON-like object from text."""
    start = text.find("{")
    if start == -1:
        return None

    # Find the matching closing brace
    depth = 0
    in_string = False
    escape_next = False
    end = start

    for i in range(start, len(text)):
        ch = text[i]
        if escape_next:
            escape_next = False
            continue
        if ch == "\\":
            escape_next = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                end = i
                return text[start:end + 1]

    # If we didn't find matching brace, return from start to end
    return text[start:]
