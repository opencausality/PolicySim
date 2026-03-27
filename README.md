<div align="center">

# PolicySim

**Causal simulation of policy and rule changes — before you deploy them.**

Stress-test any rule change against a structural causal model of its consequences.

[![CI](https://github.com/opencausality/policysim/actions/workflows/ci.yml/badge.svg)](https://github.com/opencausality/policysim/actions)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

</div>

---

## What is PolicySim?

PolicySim extracts a causal model from policy documents and historical outcome data, then
simulates the downstream consequences of any proposed rule change — **before the change
is implemented**.

```
Policy text + historical outcomes
            │
            ▼ LLM extraction
      PolicyRules  ──────────────────────────────────┐
            │                                         │
            ▼ calibration                             │
   Causal Graph (rules → outcomes)                   │
            │                                         │
            ▼ do-calculus                             │
   Simulate: "change rule X to Y"  ←──────────────────┘
            │
            ▼
   Outcome deltas + confidence intervals
```

### Key Features

- 📋 **Policy-to-graph** — LLM extracts structured causal rules from any policy document
- 🔁 **Causal simulation** — do-calculus propagation through rule→outcome graph
- 📊 **Confidence intervals** — Monte Carlo runs quantify uncertainty
- 🔍 **What-if interface** — simulate any rule change before deploying it
- 🏠 **Local-first** — Ollama default, no API key required
- 🔌 **Multi-provider** — Ollama, OpenAI, Anthropic, Groq, Mistral, Together AI

---

## Why Not Just Run a Spreadsheet Model?

Spreadsheet models are lookup tables: `if rule X then outcome Y`. They treat rules as
independent levers. But rules interact — changing one rule often affects others' downstream effects.

**PolicySim builds a causal graph**: rules have dependencies, outcomes have cascading effects,
and interventions propagate through the structure.

| | Spreadsheet | Analytics Dashboard | PolicySim |
|---|---|---|---|
| **Model type** | Lookup table | Historical correlation | Structural causal model |
| **Rule interactions** | Manual, error-prone | Ignored | Explicitly modeled |
| **Uncertainty** | None | Standard error | Confidence intervals via Monte Carlo |
| **New rules** | Requires manual coding | Cannot simulate | Extracted and simulated automatically |
| **Counterfactuals** | Impossible | Impossible | First-class feature |
| **Data source** | Manual entry | BI queries | Policy text + CSV outcome data |
| **Auditability** | Black box | Statistical noise | Every causal path is traceable |

### Concrete Example

**Scenario**: Your e-commerce platform is considering raising the free shipping threshold
from $50 to $75. Your analytics team runs correlations: customers who spend >$75 have
30% higher LTV. They recommend the change.

**What correlation misses**: Raising the threshold doesn't make customers spend more.
It removes the incentive for a specific segment (the $50–$74 range) to complete their order.
That segment may churn, taking their baseline spend with them.

**PolicySim simulation:**
```
Simulating: raise free_shipping_threshold from $50 to $75

Outcome deltas (500 Monte Carlo runs, 95% CI):

  average_order_value   +$8.40  (+12.3%)  [CI: +$5.20 to +$11.60]
  conversion_rate       -3.1%             [CI: -4.8% to -1.4%]  ← the hidden cost
  monthly_revenue       -$4,200 (-2.8%)   [CI: -$6,100 to -$2,300]
  customer_churn        +0.8pp            [CI: +0.3pp to +1.4pp]

Causal paths triggered:
  free_shipping_threshold ↑ → incentive_to_reach_threshold ↓
                            → cart_abandonment ↑ → conversion_rate ↓ → revenue ↓
  free_shipping_threshold ↑ → avg_order_value ↑ (for customers who complete orders)

Net effect: revenue NEGATIVE despite higher average order value.
```

The spreadsheet model said +12% AOV. The causal model said -2.8% revenue.

---

## Installation

```bash
pip install policysim
# or
uv add policysim
```

**Requirements**: Python 3.10+. Local Ollama for LLM extraction (or any supported cloud provider).

---

## Quick Start

### 1. Build a causal model from your policy

```bash
policysim build \
  --policy pricing_policy.txt \
  --data historical_outcomes.csv \
  --output pricing_model.json
```

Output:
```
Extracting policy rules...
  Found 5 rules:
    R1: volume_discount_rule        → [revenue, avg_order_value, loyalty_tier]
    R2: new_customer_discount_rule  → [new_customer_acquisition, churn_rate]
    R3: loyalty_tier_pricing        → [retention, revenue]
    R4: free_shipping_threshold     → [conversion_rate, avg_order_value, cart_abandonment]
    R5: dynamic_surge_pricing       → [revenue, customer_satisfaction, churn_rate]

Calibrating causal effects from historical data...
  Calibrated 12 causal edges

Causal model saved → pricing_model.json
```

### 2. Simulate a rule change

```bash
policysim simulate \
  --model pricing_model.json \
  --change "raise free_shipping_threshold from 50 to 75"
```

Output:
```
PolicySim — Simulation Report
══════════════════════════════

Rule changed: free_shipping_threshold
Change: $50 → $75 (+50% increase)
Simulations: 500 Monte Carlo runs

Outcome Projections (95% confidence intervals):

  conversion_rate       -3.1%   [CI: -4.8% to -1.4%]  ⚠️ NEGATIVE
  avg_order_value      +12.3%   [CI: +$5.20 to +$11.60]  ✅ POSITIVE
  cart_abandonment     +4.2pp   [CI: +2.1pp to +6.4pp]  ⚠️ NEGATIVE
  monthly_revenue       -2.8%   [CI: -4.1% to -1.5%]  ⚠️ NEGATIVE
  customer_churn        +0.8pp  [CI: +0.3pp to +1.4pp]  ⚠️ NEGATIVE

Causal paths:
  free_shipping_threshold → cart_abandonment → conversion_rate (confidence: 0.82)
  free_shipping_threshold → avg_order_value (confidence: 0.71)
  conversion_rate → monthly_revenue (confidence: 0.94)

Verdict: NET NEGATIVE — revenue impact outweighs order value gains.
Recommendations:
  Consider threshold of $60–$65 as a compromise point.
  Test with A/B experiment on 5% traffic before full rollout.
```

### 3. Interactive what-if exploration

```bash
policysim what-if --model pricing_model.json
```

Opens an interactive REPL to test multiple rule changes.

---

## CLI Reference

```bash
# Build causal model from policy document + outcome data
policysim build --policy policy.txt --data outcomes.csv --output model.json
policysim build --policy policy.txt --data outcomes.csv --output model.json --show

# Simulate a rule change
policysim simulate --model model.json --change "description of change"
policysim simulate --model model.json --change "description" --output result.json

# List all simulatable rules
policysim what-if --model model.json

# Visualize the causal model
policysim show --model model.json

# Check LLM provider connectivity
policysim providers

# Start REST API server
policysim serve --port 8000
```

---

## Architecture

```
Policy Document (text)
        │
        ▼
┌───────────────────┐
│  Policy Extractor │  ← LLM extracts structured rules
│  (extraction/)    │    e.g. "when order > $50 → free shipping"
└───────────────────┘
        │ list[PolicyRule]
        ▼
┌───────────────────┐
│  Causal Builder   │  ← Builds DAG: rules → intermediate outcomes → final metrics
│  (causal/)        │    Calibrates edge weights from historical data
└───────────────────┘
        │ PolicyModel (DAG)
        ▼
┌───────────────────┐
│  Simulation Engine│  ← do-operator: change rule → propagate effects
│  (simulation/)    │    Monte Carlo over edge weight uncertainty
└───────────────────┘
        │ SimulationResult
        ▼
┌───────────────────┐
│  Report           │  ← Per-outcome deltas + confidence intervals
│                   │    Causal path traces
└───────────────────┘
```

---

## Input Formats

### Policy document (any plain text)

```
Pricing Policy v3.2

1. Volume Discount Rule
When a customer's monthly order value exceeds $500, apply a 10% discount
on all subsequent orders in that month.

2. Free Shipping Threshold
Orders above $50 qualify for free standard shipping. This threshold may
be adjusted quarterly based on logistics cost reviews.
...
```

### Historical outcome data (CSV)

```csv
month,revenue,new_customers,churn_rate,avg_order_value,discount_cost,cart_abandonment
2025-01,142500,312,0.042,67.80,8430,0.31
2025-02,138200,287,0.048,65.20,7920,0.34
...
```

---

## Configuration

```env
# LLM provider for rule extraction
POLICYSIM_LLM_PROVIDER=ollama
POLICYSIM_LLM_MODEL=ollama/llama3.1

# Cloud providers
POLICYSIM_LLM_PROVIDER=anthropic
ANTHROPIC_API_KEY=sk-ant-...

# Simulation settings
POLICYSIM_MC_RUNS=500              # Monte Carlo simulation runs
POLICYSIM_CONFIDENCE_THRESHOLD=0.5  # minimum edge strength to include

# Logging
POLICYSIM_LOG_LEVEL=INFO
```

---

## Use Cases

| Domain | Example | What PolicySim simulates |
|--------|---------|--------------------------|
| **E-commerce** | Raise free shipping threshold | Conversion rate, cart abandonment, revenue |
| **Content moderation** | Lower toxicity threshold by 10% | False positives, user churn, appeals volume |
| **Financial services** | Tighten credit score cutoff | Approval rate, default rate, revenue |
| **SaaS pricing** | Add usage-based tier | Upgrade rate, churn, ARPU |
| **Operations** | Change escalation SLA from 4h to 2h | Support cost, resolution time, CSAT |
| **HR** | Adjust performance review threshold | Promotion rate, attrition, team satisfaction |

---

## Data Model

```python
@dataclass
class PolicyRule:
    rule_id: str
    name: str
    condition: str           # "when order_value > threshold"
    action: str              # "apply 10% discount"
    affected_outcomes: list[str]
    confidence: float

@dataclass
class SimulationResult:
    changed_rule: str
    change_description: str
    scenario_outcomes: list[ScenarioOutcome]   # per-metric deltas + CIs
    overall_impact: str
    recommendations: list[str]
    mc_runs: int
```

---

## Philosophy

PolicySim is built on the principle that **policy decisions should be grounded in causal evidence**.

- 🏠 **Local-first**: Ollama default — your policy documents never leave your machine
- 🔓 **Open source**: All simulation logic is MIT licensed
- 🚫 **No telemetry**: Zero data collection
- 🧠 **Causal, not correlational**: Structural simulation, not historical extrapolation

---

## Contributing

PolicySim is free for personal, educational, and research use.
If you're building commercial policy analytics on top of PolicySim, consider contributing
simulation improvements or domain-specific calibration datasets back to the project.

*"Simulate the future before you create it."*
