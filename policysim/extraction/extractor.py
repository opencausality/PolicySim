"""Policy extractor — uses LLM to extract rules and causal effects.

The ``PolicyExtractor`` orchestrates two LLM calls:
1. Extract structured policy rules from raw policy text.
2. Identify causal effects from rules to outcome metrics, calibrated by data.
"""

from __future__ import annotations

import json
import logging

import pandas as pd

from policysim.config import PolicySimSettings, get_settings
from policysim.data.schema import PolicyEffect, PolicyRule
from policysim.exceptions import PolicyParseError
from policysim.llm.adapter import LLMAdapter
from policysim.llm.parsers import parse_effects, parse_policy_rules
from policysim.llm.prompts import (
    EFFECT_EXTRACTION_PROMPT,
    POLICY_EXTRACTION_PROMPT,
    RETRY_PROMPT,
    SYSTEM_PROMPT,
)

logger = logging.getLogger("policysim.extraction")

# ── Schema strings for retry prompts ─────────────────────────────────────────

_RULES_SCHEMA = (
    '{"rules": [{"rule_id": "R1", "name": "...", "condition": "...", '
    '"action": "...", "affected_outcomes": [...], "confidence": 0.8, "evidence": "..."}]}'
)

_EFFECTS_SCHEMA = (
    '{"effects": [{"cause": "rule_name", "effect": "outcome_metric", '
    '"direction": "INCREASES", "magnitude": 0.3, "evidence": "..."}]}'
)


class PolicyExtractor:
    """Orchestrates LLM-based extraction of policy rules and causal effects.

    Parameters
    ----------
    adapter:
        LLM adapter to use.  Creates a default instance if omitted.
    settings:
        Application settings.  Uses the global singleton if omitted.
    """

    def __init__(
        self,
        adapter: LLMAdapter | None = None,
        settings: PolicySimSettings | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._adapter = adapter or LLMAdapter(self._settings)

    # ── Public API ────────────────────────────────────────────────────────

    def extract_rules(self, policy_text: str) -> list[PolicyRule]:
        """Use LLM to extract structured policy rules from text.

        Sends the policy text through the extraction prompt, parses the
        response, and validates each rule against the Pydantic schema.
        If initial parsing fails, retries once with a stricter prompt.

        Parameters
        ----------
        policy_text:
            Full text of the policy document.

        Returns
        -------
        list[PolicyRule]
            Validated policy rules whose confidence meets the threshold.

        Raises
        ------
        PolicyParseError
            If both the initial attempt and retry fail to produce valid output.
        """
        logger.info("Extracting policy rules (%.0f characters)", len(policy_text))

        prompt = POLICY_EXTRACTION_PROMPT.format(policy_text=policy_text)
        raw = self._adapter.complete(prompt, system=SYSTEM_PROMPT)

        try:
            rules = parse_policy_rules(raw)
        except PolicyParseError as exc:
            logger.warning("Initial rule extraction failed: %s — retrying", exc)
            retry_prompt = RETRY_PROMPT.format(
                schema=_RULES_SCHEMA,
                original_prompt=prompt,
            )
            raw = self._adapter.complete(retry_prompt, system=SYSTEM_PROMPT)
            rules = parse_policy_rules(raw)  # Let this raise if it still fails

        # Filter by confidence threshold
        threshold = self._settings.confidence_threshold
        filtered = [r for r in rules if r.confidence >= threshold]
        dropped = len(rules) - len(filtered)
        if dropped:
            logger.info(
                "Dropped %d rule(s) below confidence threshold %.2f",
                dropped,
                threshold,
            )

        logger.info("Extracted %d rule(s) above threshold", len(filtered))
        return filtered

    def extract_effects(
        self,
        rules: list[PolicyRule],
        outcomes_df: pd.DataFrame,
    ) -> list[PolicyEffect]:
        """Use LLM to identify causal effects from rules to outcome metrics.

        Sends the rules and a statistical summary of the outcome data to the
        LLM to identify which rules causally affect which metrics, in which
        direction, and with what approximate magnitude.

        Parameters
        ----------
        rules:
            Extracted policy rules.
        outcomes_df:
            Historical outcome data frame.

        Returns
        -------
        list[PolicyEffect]
            Validated causal effects.

        Raises
        ------
        PolicyParseError
            If both the initial attempt and retry fail.
        """
        if not rules:
            logger.warning("No rules provided to extract_effects — returning empty list")
            return []

        # Build a data summary for the prompt
        numeric_cols = outcomes_df.select_dtypes(include="number").columns.tolist()
        data_summary = self._build_data_summary(outcomes_df, numeric_cols)
        outcome_metrics = numeric_cols

        rules_json = json.dumps(
            [r.model_dump(exclude={"evidence"}) for r in rules],
            indent=2,
        )

        logger.info(
            "Extracting effects for %d rule(s) against %d metric(s)",
            len(rules),
            len(outcome_metrics),
        )

        prompt = EFFECT_EXTRACTION_PROMPT.format(
            rules_json=rules_json,
            outcome_metrics=", ".join(outcome_metrics),
            data_summary=data_summary,
        )
        raw = self._adapter.complete(prompt, system=SYSTEM_PROMPT)

        try:
            effects = parse_effects(raw)
        except PolicyParseError as exc:
            logger.warning("Initial effect extraction failed: %s — retrying", exc)
            retry_prompt = RETRY_PROMPT.format(
                schema=_EFFECTS_SCHEMA,
                original_prompt=prompt,
            )
            raw = self._adapter.complete(retry_prompt, system=SYSTEM_PROMPT)
            effects = parse_effects(raw)

        # Normalise effect metric names to match the data frame columns
        valid_metrics = set(outcome_metrics)
        normalised: list[PolicyEffect] = []
        for eff in effects:
            if eff.effect in valid_metrics:
                normalised.append(eff)
            else:
                logger.debug(
                    "Dropping effect '%s → %s': '%s' not in outcome metrics",
                    eff.cause,
                    eff.effect,
                    eff.effect,
                )

        logger.info(
            "Identified %d valid causal effect(s) (%d dropped — unknown metric)",
            len(normalised),
            len(effects) - len(normalised),
        )
        return normalised

    # ── Internals ─────────────────────────────────────────────────────────

    @staticmethod
    def _build_data_summary(df: pd.DataFrame, columns: list[str]) -> str:
        """Return a compact statistical summary string for the prompt."""
        lines = []
        for col in columns:
            if col in df.columns and pd.api.types.is_numeric_dtype(df[col]):
                series = df[col].dropna()
                lines.append(
                    f"  {col}: mean={series.mean():.2f}, std={series.std():.2f}, "
                    f"min={series.min():.2f}, max={series.max():.2f}"
                )
        return "\n".join(lines) if lines else "  (no numeric columns)"
