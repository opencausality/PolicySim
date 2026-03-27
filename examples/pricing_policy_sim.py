"""Example: Simulate the impact of pricing policy changes on business metrics.

Demonstrates the full PolicySim pipeline:
1. Load a pricing policy document
2. Extract causal rules via LLM
3. Build the causal policy graph calibrated to historical outcomes
4. Simulate multiple rule change scenarios
5. Compare scenarios to identify the highest-impact change

Run:
    python examples/pricing_policy_sim.py
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from policysim.causal.builder import build_policy_graph, calibrate_from_data
from policysim.config import Settings, configure_logging
from policysim.data.loader import load_outcomes
from policysim.data.schema import PolicyEffect, PolicyModel
from policysim.extraction.extractor import PolicyExtractor
from policysim.llm.adapter import LLMAdapter
from policysim.simulation.engine import SimulationEngine

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(name)s | %(message)s")
configure_logging()

POLICY_FILE = Path(__file__).parent.parent / "tests" / "fixtures" / "pricing_policy.txt"
OUTCOMES_FILE = Path(__file__).parent.parent / "tests" / "fixtures" / "historical_outcomes.csv"


def main() -> None:
    """Run the full PolicySim pipeline on the pricing policy example."""
    settings = Settings()

    # ── Load policy document ───────────────────────────────────────────────────
    policy_text = POLICY_FILE.read_text(encoding="utf-8")
    print(f"Policy document: {POLICY_FILE.name} ({len(policy_text)} chars)")

    # ── Extract policy rules ───────────────────────────────────────────────────
    adapter = LLMAdapter(settings=settings)
    extractor = PolicyExtractor(adapter=adapter, settings=settings)

    print("\nExtracting policy rules...")
    rules = extractor.extract(policy_text)
    print(f"  Extracted {len(rules)} rules:")
    for rule in rules:
        print(f"  [{rule.rule_id}] {rule.name} (confidence={rule.confidence:.2f})")
        print(f"    Condition: {rule.condition}")
        print(f"    Action: {rule.action}")
        print(f"    Affects: {', '.join(rule.affected_outcomes)}")

    # ── Load historical outcomes ───────────────────────────────────────────────
    outcomes_df = load_outcomes(OUTCOMES_FILE)
    outcome_metrics = [c for c in outcomes_df.columns if c != "month"]
    print(f"\nHistorical data: {len(outcomes_df)} time periods")
    print(f"Outcome metrics: {outcome_metrics}")
    print("\nBaseline statistics:")
    for col in outcome_metrics:
        print(f"  {col}: mean={outcomes_df[col].mean():.2f}, std={outcomes_df[col].std():.2f}")

    # ── Build causal graph ─────────────────────────────────────────────────────
    # In a real scenario, effects would be extracted from the policy + domain knowledge
    # For this example, we use a representative set of known effects

    from datetime import datetime, timezone

    effects = [
        PolicyEffect(cause="volume_discount", effect="avg_order_value", direction="INCREASES", magnitude=0.4),
        PolicyEffect(cause="volume_discount", effect="revenue", direction="DECREASES", magnitude=0.1),
        PolicyEffect(cause="free_shipping", effect="conversion_rate", direction="INCREASES", magnitude=0.5),
        PolicyEffect(cause="free_shipping", effect="avg_order_value", direction="INCREASES", magnitude=0.3),
        PolicyEffect(cause="surge_pricing", effect="revenue", direction="INCREASES", magnitude=0.25),
        PolicyEffect(cause="surge_pricing", effect="conversion_rate", direction="DECREASES", magnitude=0.15),
        PolicyEffect(cause="avg_order_value", effect="revenue", direction="INCREASES", magnitude=0.8),
        PolicyEffect(cause="conversion_rate", effect="revenue", direction="INCREASES", magnitude=0.6),
    ]

    rule_names = [r.name for r in rules]
    nodes = rule_names + outcome_metrics
    edges = [
        {"source": e.cause, "target": e.effect, "direction": e.direction, "magnitude": e.magnitude}
        for e in effects
        if e.cause in nodes and e.effect in nodes
    ]

    baseline_stats = {
        col: {
            "mean": float(outcomes_df[col].mean()),
            "std": float(outcomes_df[col].std()),
            "min": float(outcomes_df[col].min()),
            "max": float(outcomes_df[col].max()),
        }
        for col in outcome_metrics
    }

    model = PolicyModel(
        rules=rules,
        effects=effects,
        outcome_metrics=outcome_metrics,
        nodes=nodes,
        edges=edges,
        source_policy=POLICY_FILE.name,
        created_at=datetime.now(tz=timezone.utc).isoformat(),
        baseline_stats=baseline_stats,
    )

    print(f"\nPolicy model: {len(model.nodes)} nodes, {len(model.edges)} edges")

    # ── Run simulations ────────────────────────────────────────────────────────
    engine = SimulationEngine(model)

    scenarios = [
        ("volume_discount", "Increase discount from 10% to 15%", 1.5),
        ("free_shipping", "Lower free shipping threshold from $75 to $50", 1.3),
        ("surge_pricing", "Remove surge pricing entirely", 0.0),
    ]

    print("\n" + "═" * 70)
    print("POLICY SIMULATION RESULTS")
    print("═" * 70)

    all_results = []
    for rule_name, description, factor in scenarios:
        # Check if rule was extracted
        if not any(r.name == rule_name for r in rules):
            print(f"\n⚠️  Rule '{rule_name}' not found in extracted rules. Skipping.")
            continue

        print(f"\n📋 Scenario: {description}")
        print(f"   Rule: {rule_name}, Change factor: {factor:.1f}x")

        result = engine.simulate_rule_change(
            changed_rule=rule_name,
            change_description=description,
            change_factor=factor,
        )
        all_results.append((description, result))

        if result.scenario_outcomes:
            for outcome in sorted(result.scenario_outcomes, key=lambda o: abs(o.delta_pct), reverse=True):
                direction = "▲" if outcome.delta > 0 else "▼"
                print(
                    f"   {direction} {outcome.outcome_name}: "
                    f"{outcome.baseline_value:.1f} → {outcome.simulated_value:.1f} "
                    f"({outcome.delta_pct:+.1f}%) "
                    f"[95% CI: {outcome.confidence_lower:.1f}–{outcome.confidence_upper:.1f}]"
                )
        else:
            print("   No downstream outcomes affected by this rule.")

        print(f"\n   Overall: {result.overall_impact}")

        if result.recommendations:
            print("   Recommendations:")
            for rec in result.recommendations[:2]:
                print(f"   • {rec}")

    # ── Save model ────────────────────────────────────────────────────────────
    model_path = Path("pricing_policy_model.json")
    model_path.write_text(model.model_dump_json(indent=2))
    print(f"\nPolicy model saved → {model_path}")


if __name__ == "__main__":
    main()
