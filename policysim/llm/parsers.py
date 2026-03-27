"""Output parsers for LLM responses.

Design rules:
- Use ``json.loads()`` with a fallback regex stripper for LLM JSON output.
- Validate output against Pydantic schemas before returning.
- If parsing fails, the caller should retry with a stricter prompt.
- Log raw LLM output at DEBUG level for troubleshooting.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from policysim.data.schema import PolicyEffect, PolicyRule
from policysim.exceptions import PolicyParseError

logger = logging.getLogger("policysim.llm.parsers")

# ── JSON extraction helpers ───────────────────────────────────────────────────

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)
_FIRST_BRACE_RE = re.compile(r"\{[\s\S]*\}", re.DOTALL)


def _extract_json(raw: str) -> Any:
    """Extract and parse the first JSON object from a raw LLM response.

    Tries in order:
    1. Direct ``json.loads`` on the stripped response.
    2. Extract content from a markdown code fence and parse.
    3. Regex-search for the first ``{...}`` block and parse.

    Parameters
    ----------
    raw:
        Raw text response from the LLM.

    Returns
    -------
    Any
        The parsed Python object (typically a dict).

    Raises
    ------
    PolicyParseError
        If none of the strategies succeed.
    """
    logger.debug("Raw LLM output: %s", raw[:500])

    text = raw.strip()

    # Strategy 1 — direct parse
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Strategy 2 — strip markdown fences
    fence_match = _JSON_FENCE_RE.search(text)
    if fence_match:
        try:
            return json.loads(fence_match.group(1).strip())
        except json.JSONDecodeError:
            pass

    # Strategy 3 — find first {...} block
    brace_match = _FIRST_BRACE_RE.search(text)
    if brace_match:
        try:
            return json.loads(brace_match.group(0))
        except json.JSONDecodeError:
            pass

    raise PolicyParseError(
        f"Could not extract valid JSON from LLM response. "
        f"First 300 chars: {raw[:300]!r}"
    )


# ── Policy rule parser ────────────────────────────────────────────────────────


def parse_policy_rules(llm_output: str) -> list[PolicyRule]:
    """Parse LLM output into a list of ``PolicyRule`` objects.

    Parameters
    ----------
    llm_output:
        Raw text response from the LLM.

    Returns
    -------
    list[PolicyRule]
        Validated policy rules.

    Raises
    ------
    PolicyParseError
        If JSON cannot be extracted or does not match the expected schema.
    """
    data = _extract_json(llm_output)

    if not isinstance(data, dict):
        raise PolicyParseError(
            f"Expected a JSON object with a 'rules' key, got {type(data).__name__}."
        )

    rules_data = data.get("rules")
    if not isinstance(rules_data, list):
        raise PolicyParseError(
            f"Expected 'rules' to be a list, got {type(rules_data).__name__}. "
            f"Full response: {data}"
        )

    rules: list[PolicyRule] = []
    errors: list[str] = []

    for i, item in enumerate(rules_data):
        try:
            rule = PolicyRule.model_validate(item)
            rules.append(rule)
        except Exception as exc:
            errors.append(f"Rule[{i}]: {exc}")

    if errors:
        logger.warning(
            "Skipped %d rule(s) due to validation errors: %s",
            len(errors),
            errors,
        )

    if not rules and rules_data:
        raise PolicyParseError(
            f"All {len(rules_data)} rule(s) failed validation. Errors: {errors}"
        )

    logger.info("Parsed %d policy rule(s) from LLM output", len(rules))
    return rules


# ── Effect parser ─────────────────────────────────────────────────────────────


def parse_effects(llm_output: str) -> list[PolicyEffect]:
    """Parse LLM output into a list of ``PolicyEffect`` objects.

    Parameters
    ----------
    llm_output:
        Raw text response from the LLM.

    Returns
    -------
    list[PolicyEffect]
        Validated policy effects.

    Raises
    ------
    PolicyParseError
        If JSON cannot be extracted or does not match the expected schema.
    """
    data = _extract_json(llm_output)

    if not isinstance(data, dict):
        raise PolicyParseError(
            f"Expected a JSON object with an 'effects' key, got {type(data).__name__}."
        )

    effects_data = data.get("effects")
    if not isinstance(effects_data, list):
        raise PolicyParseError(
            f"Expected 'effects' to be a list, got {type(effects_data).__name__}. "
            f"Full response: {data}"
        )

    effects: list[PolicyEffect] = []
    errors: list[str] = []

    for i, item in enumerate(effects_data):
        try:
            effect = PolicyEffect.model_validate(item)
            effects.append(effect)
        except Exception as exc:
            errors.append(f"Effect[{i}]: {exc}")

    if errors:
        logger.warning(
            "Skipped %d effect(s) due to validation errors: %s",
            len(errors),
            errors,
        )

    logger.info("Parsed %d causal effect(s) from LLM output", len(effects))
    return effects


# ── Change description parser ─────────────────────────────────────────────────


def parse_change_response(llm_output: str) -> tuple[str | None, float]:
    """Parse the LLM's response to a change description prompt.

    Parameters
    ----------
    llm_output:
        Raw text response from the LLM.

    Returns
    -------
    tuple[str | None, float]
        ``(rule_name, change_factor)``.  ``rule_name`` is ``None`` if the LLM
        could not match a rule.
    """
    try:
        data = _extract_json(llm_output)
    except PolicyParseError:
        logger.warning("Could not parse change response JSON; defaulting to no match.")
        return None, 1.0

    if isinstance(data, dict):
        rule_name = data.get("rule_name")
        change_factor = float(data.get("change_factor", 1.0))
        return rule_name, change_factor

    return None, 1.0
