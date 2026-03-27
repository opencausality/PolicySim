"""Scenario utilities for PolicySim.

Provides helpers to:
- List all rules that can be simulated (have causal effects).
- Parse natural language change descriptions into (rule_name, change_factor).
"""

from __future__ import annotations

import logging
import re

from policysim.data.schema import PolicyModel

logger = logging.getLogger("policysim.simulation.scenarios")

# ── Regex patterns for simple change descriptions ─────────────────────────────

# e.g. "increase by 50%", "increase 50%"
_INCREASE_RE = re.compile(r"\bincrease\b.*?(\d+(?:\.\d+)?)\s*%", re.IGNORECASE)
# e.g. "decrease by 20%", "reduce by 20%"
_DECREASE_RE = re.compile(r"\b(?:decrease|reduce|lower)\b.*?(\d+(?:\.\d+)?)\s*%", re.IGNORECASE)
# e.g. "double", "triple"
_MULTIPLIER_WORDS = {"double": 2.0, "triple": 3.0, "quadruple": 4.0, "halve": 0.5}
# e.g. "disable", "remove", "turn off"
_DISABLE_RE = re.compile(r"\b(?:disable|remove|turn off|deactivate)\b", re.IGNORECASE)
# e.g. "enable", "turn on", "activate"
_ENABLE_RE = re.compile(r"\b(?:enable|turn on|activate|restore)\b", re.IGNORECASE)
# e.g. "strengthen" (without a percentage)
_STRENGTHEN_RE = re.compile(r"\b(?:strengthen|boost|amplify)\b", re.IGNORECASE)
# e.g. "weaken", "soften"
_WEAKEN_RE = re.compile(r"\b(?:weaken|soften|reduce strength)\b", re.IGNORECASE)


def list_scenarios(model: PolicyModel) -> list[dict]:
    """List all policy rules that can be meaningfully simulated.

    A rule is simulatable if it has at least one causal effect defined
    in the model.

    Parameters
    ----------
    model:
        The policy model.

    Returns
    -------
    list[dict]
        Each entry contains:
        - ``rule_id``: the rule's ID
        - ``rule_name``: the rule's name
        - ``condition``: when the rule triggers
        - ``action``: what the rule does
        - ``affected_outcomes``: outcome metrics affected by this rule
        - ``example_change``: a suggested change description for the CLI
    """
    effect_map: dict[str, list[str]] = {}
    for eff in model.effects:
        effect_map.setdefault(eff.cause, []).append(eff.effect)

    scenarios = []
    for rule in model.rules:
        affected = effect_map.get(rule.name, rule.affected_outcomes)
        if not affected:
            continue
        scenarios.append(
            {
                "rule_id": rule.rule_id,
                "rule_name": rule.name,
                "condition": rule.condition,
                "action": rule.action,
                "affected_outcomes": affected,
                "example_change": f'increase {rule.name} by 50%',
            }
        )

    logger.debug("Found %d simulatable scenario(s)", len(scenarios))
    return scenarios


def parse_change_description(
    description: str,
    model: PolicyModel,
) -> tuple[str, float]:
    """Parse a natural language change description into (rule_name, change_factor).

    This function first tries a regex-based parse for common patterns, then
    falls back to fuzzy string matching against rule names.

    Parameters
    ----------
    description:
        Natural language change description, e.g.
        ``"increase volume_discount by 50%"`` or
        ``"disable new_customer_offer"``.
    model:
        The policy model (used to resolve rule names).

    Returns
    -------
    tuple[str, float]
        ``(rule_name, change_factor)``.
        ``rule_name`` is the matched rule's ``name`` field.
        ``change_factor`` is the multiplier to apply (1.0 = no change).

    Raises
    ------
    ValueError
        If no matching rule is found in the model.
    """
    rule_names = [r.name for r in model.rules]

    # ── Step 1: identify the rule ──────────────────────────────────────────
    matched_rule = _find_rule_in_description(description, rule_names)
    if matched_rule is None:
        # Try matching by rule_id too
        rule_by_id = {r.rule_id.lower(): r.name for r in model.rules}
        matched_rule = _find_rule_in_description(description, list(rule_by_id.keys()))
        if matched_rule and matched_rule in rule_by_id:
            matched_rule = rule_by_id[matched_rule]

    if matched_rule is None:
        raise ValueError(
            f"Could not identify a rule in description: '{description}'. "
            f"Available rules: {rule_names}"
        )

    # ── Step 2: identify the change factor ────────────────────────────────
    change_factor = _parse_factor(description)

    logger.info(
        "Parsed change description: rule='%s', factor=%.2f",
        matched_rule,
        change_factor,
    )
    return matched_rule, change_factor


# ── Internal helpers ──────────────────────────────────────────────────────────


def _find_rule_in_description(description: str, rule_names: list[str]) -> str | None:
    """Find the first rule name mentioned in the description (case-insensitive)."""
    desc_lower = description.lower()
    # Try exact match first (longest match wins to avoid prefix conflicts)
    sorted_names = sorted(rule_names, key=len, reverse=True)
    for name in sorted_names:
        if name.lower() in desc_lower:
            return name
    return None


def _parse_factor(description: str) -> float:
    """Extract a numeric change factor from a natural language description."""
    # Check for disable/remove
    if _DISABLE_RE.search(description):
        return 0.0

    # Check for enable/restore (treat as default = 1.0 baseline)
    if _ENABLE_RE.search(description):
        return 1.0

    # Check for multiplier words
    desc_lower = description.lower()
    for word, factor in _MULTIPLIER_WORDS.items():
        if word in desc_lower:
            return factor

    # Check for percentage increase
    inc_match = _INCREASE_RE.search(description)
    if inc_match:
        pct = float(inc_match.group(1))
        return 1.0 + pct / 100.0

    # Check for percentage decrease
    dec_match = _DECREASE_RE.search(description)
    if dec_match:
        pct = float(dec_match.group(1))
        return max(0.0, 1.0 - pct / 100.0)

    # Check for strengthen/weaken without a percentage
    if _STRENGTHEN_RE.search(description):
        return 1.5
    if _WEAKEN_RE.search(description):
        return 0.5

    # Look for a raw numeric value like "factor 2" or "×1.5"
    raw_num = re.search(r"[×x]\s*(\d+(?:\.\d+)?)", description)
    if raw_num:
        return float(raw_num.group(1))

    # Default: no change
    logger.debug("Could not parse change factor from '%s' — defaulting to 1.0", description)
    return 1.0
