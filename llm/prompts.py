"""LLM prompt templates for policy extraction and effect identification.

Prompt design principles:
1. Ask the LLM to return ONLY JSON — no markdown, no prose.
2. Extract structured policy rules with condition / action / affected outcomes.
3. Distinguish correlation from causation in the effect extraction prompt.
4. Include few-shot examples for consistent output.
5. Handle ambiguous causality gracefully (low confidence, don't drop).
"""

from __future__ import annotations

# ── System prompt ─────────────────────────────────────────────────────────────

SYSTEM_PROMPT = (
    "You are PolicySim — an expert policy analysis assistant. "
    "Your task is to extract causal rules from policy documents and identify "
    "their effects on measurable business outcomes. "
    "You MUST respond with valid JSON only. No markdown fences, no backticks, "
    "no explanation outside the JSON structure. "
    "Be precise: extract only rules that have a clear mechanism, not vague statements."
)

# ── Policy rule extraction prompt ─────────────────────────────────────────────

POLICY_EXTRACTION_PROMPT = """\
You are a policy analysis expert. Extract all causal rules from this policy document.

Policy text:
{policy_text}

For each rule, extract:
- rule_id: short identifier like "R1", "R2", etc.
- name: short snake_case identifier (e.g. "volume_discount", "new_customer_offer")
- condition: when does this rule apply? (natural language, concise)
- action: what does this rule do when triggered? (natural language, concise)
- affected_outcomes: which business metrics does this rule likely affect?
  Common metrics: revenue, churn_rate, new_customers, avg_order_value, discount_cost, customer_complaints, cost
- confidence: how confident are you this is a real actionable causal rule? (0.0-1.0)
  1.0 = explicitly stated mechanism, 0.5 = implied, 0.3 = vague or ambiguous
- evidence: quote the exact sentence(s) from the policy text this rule came from

Return ONLY valid JSON (no markdown, no backticks):
{{"rules": [
  {{
    "rule_id": "R1",
    "name": "volume_discount",
    "condition": "when monthly order value exceeds $500",
    "action": "apply 10% discount on subsequent orders",
    "affected_outcomes": ["revenue", "discount_cost", "avg_order_value"],
    "confidence": 0.9,
    "evidence": "When a customer's monthly order value exceeds $500, apply a 10% discount."
  }}
]}}

### Few-shot example

Policy text: "All orders over $200 receive free shipping. This is expected to increase order frequency."

Output:
{{"rules": [
  {{
    "rule_id": "R1",
    "name": "free_shipping_threshold",
    "condition": "when order total exceeds $200",
    "action": "provide free shipping",
    "affected_outcomes": ["revenue", "avg_order_value", "new_customers"],
    "confidence": 0.85,
    "evidence": "All orders over $200 receive free shipping. This is expected to increase order frequency."
  }}
]}}

Now extract rules from the policy text above. Return ONLY JSON."""

# ── Effect extraction prompt ──────────────────────────────────────────────────

EFFECT_EXTRACTION_PROMPT = """\
Given these policy rules and the following outcome data summary, identify the causal effects between rules and outcome metrics.

Rules:
{rules_json}

Outcome metrics available:
{outcome_metrics}

Outcome data summary (mean ± std for each metric):
{data_summary}

For each (rule → outcome) pair that has a plausible causal relationship:
- cause: the rule name (use the "name" field from the rule)
- effect: the outcome metric name (must be one of the available metrics)
- direction: INCREASES | DECREASES | NEUTRAL
- magnitude: estimated normalised effect size (0.0 = no effect, 1.0 = large effect)
  Use the data summary to calibrate: if the rule affects a metric strongly, use 0.6-0.9;
  weak or indirect effects use 0.1-0.4
- evidence: brief reasoning for why this effect exists

Only include pairs where there is a plausible causal mechanism — not just correlation.
Do NOT include trivially obvious entries with NEUTRAL direction; omit those.

Return ONLY valid JSON (no markdown, no backticks):
{{"effects": [
  {{
    "cause": "volume_discount",
    "effect": "revenue",
    "direction": "DECREASES",
    "magnitude": 0.3,
    "evidence": "Applying a discount directly reduces per-order revenue."
  }},
  {{
    "cause": "volume_discount",
    "effect": "avg_order_value",
    "direction": "INCREASES",
    "magnitude": 0.4,
    "evidence": "Customers order more to reach the discount threshold."
  }}
]}}

Now identify the causal effects. Return ONLY JSON."""

# ── Retry prompt (stricter formatting) ────────────────────────────────────────

RETRY_PROMPT = """\
Your previous response was not valid JSON. Please try again.

Return ONLY a raw JSON object — no markdown code fences, no backticks, \
no commentary. The JSON must match this schema:

{schema}

Original request:
{original_prompt}
"""

# ── Change description parsing prompt ─────────────────────────────────────────

PARSE_CHANGE_PROMPT = """\
You are given a list of policy rule names and a natural language description of a change.
Parse the change description to identify which rule is being changed and by what factor.

Available rule names: {rule_names}

Change description: "{description}"

A change_factor of 1.0 means no change.
- "increase by 50%" → change_factor = 1.5
- "decrease by 20%" → change_factor = 0.8
- "double" → change_factor = 2.0
- "halve" → change_factor = 0.5
- "remove" or "disable" → change_factor = 0.0
- "strengthen" (no percentage) → change_factor = 1.5
- "weaken" (no percentage) → change_factor = 0.5

Return ONLY valid JSON:
{{"rule_name": "<matched rule name from the list>", "change_factor": <float>}}

If the description does not match any rule, return:
{{"error": "No matching rule found", "rule_name": null, "change_factor": 1.0}}
"""
