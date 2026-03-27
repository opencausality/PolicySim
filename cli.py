"""PolicySim CLI — Typer-based command-line interface.

Commands:
    build      Extract a causal model from policy text + outcome CSV
    simulate   Simulate the effect of a rule change on a saved model
    what-if    List all available rule changes that can be simulated
    show       Display a summary of a saved model
    providers  List available LLM providers and status
    serve      Run the optional REST API server
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from policysim import __version__

app = typer.Typer(
    name="policysim",
    help="Causal simulation of policy and rule changes.",
    add_completion=False,
    no_args_is_help=True,
    rich_markup_mode="rich",
)
console = Console()
logger = logging.getLogger("policysim.cli")

# ── Callbacks ─────────────────────────────────────────────────────────────────


def _version_callback(value: bool) -> None:
    if value:
        console.print(f"[bold cyan]PolicySim[/] v{__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: bool = typer.Option(
        False,
        "--version",
        "-V",
        callback=_version_callback,
        is_eager=True,
        help="Show version and exit.",
    ),
    verbose: bool = typer.Option(
        False,
        "--verbose",
        "-v",
        help="Enable debug logging.",
    ),
) -> None:
    """PolicySim — simulate policy rule changes before you ship them."""
    from policysim.config import configure_logging, get_settings

    settings = get_settings()
    if verbose:
        import os
        os.environ["POLICYSIM_LOG_LEVEL"] = "DEBUG"
    configure_logging(settings)


# ── build ──────────────────────────────────────────────────────────────────────


@app.command()
def build(
    policy: Path = typer.Option(
        ...,
        "--policy",
        "-p",
        help="Path to the policy document (.txt or .md).",
        exists=True,
        readable=True,
    ),
    data: Path = typer.Option(
        ...,
        "--data",
        "-d",
        help="Path to the historical outcomes CSV file.",
        exists=True,
        readable=True,
    ),
    output: Path = typer.Option(
        ...,
        "--output",
        "-o",
        help="Where to save the extracted policy model JSON.",
    ),
    mock_llm: bool = typer.Option(
        False,
        "--mock-llm",
        help="Use a mock LLM (for testing — skips real API calls).",
    ),
    threshold: float = typer.Option(
        0.5,
        "--threshold",
        "-t",
        help="Minimum confidence to include a rule (0.0–1.0).",
        min=0.0,
        max=1.0,
    ),
    show: bool = typer.Option(
        False,
        "--show",
        "-s",
        help="Open an interactive graph visualisation after building.",
    ),
) -> None:
    """Extract a causal policy model from a text document and outcome data.

    Reads the policy document, calls the LLM to extract rules and causal
    effects, calibrates against historical outcome data, and saves the
    resulting model to a JSON file.

    Example:

        policysim build --policy pricing.txt --data outcomes.csv --output model.json
    """
    from datetime import datetime, timezone

    import pandas as pd

    from policysim.causal.builder import build_policy_graph, calibrate_from_data
    from policysim.causal.validator import validate_policy_graph
    from policysim.config import get_settings
    from policysim.data.loader import compute_baseline_stats, load_outcomes, load_policy_text
    from policysim.data.schema import PolicyModel
    from policysim.extraction.extractor import PolicyExtractor
    from policysim.graph.builder import graph_to_edge_list, save_model
    from policysim.graph.visualizer import render_graph

    settings = get_settings()
    settings_dict = {"confidence_threshold": threshold}

    # Load inputs
    console.print(f"[dim]Reading policy document: {policy}[/]")
    policy_text = load_policy_text(policy)
    console.print(f"[dim]  {len(policy_text):,} characters loaded[/]")

    console.print(f"[dim]Reading outcomes CSV: {data}[/]")
    outcomes_df = load_outcomes(data)
    console.print(f"[dim]  {len(outcomes_df)} rows × {len(outcomes_df.columns)} columns[/]")

    # Extract rules and effects
    if mock_llm:
        console.print("[yellow]Using mock LLM — results are synthetic[/]")
        rules, effects = _mock_rules_and_effects()
    else:
        from policysim.config import PolicySimSettings
        cfg = PolicySimSettings(confidence_threshold=threshold)
        extractor = PolicyExtractor(settings=cfg)

        console.print("[dim]Extracting policy rules from document…[/]")
        with console.status("Calling LLM for rule extraction…"):
            rules = extractor.extract_rules(policy_text)
        console.print(f"[green]✓[/] Extracted [bold]{len(rules)}[/] rule(s)")

        console.print("[dim]Identifying causal effects…[/]")
        with console.status("Calling LLM for effect extraction…"):
            effects = extractor.extract_effects(rules, outcomes_df)
        console.print(f"[green]✓[/] Identified [bold]{len(effects)}[/] causal effect(s)")

    # Build and calibrate graph
    graph = build_policy_graph(rules, effects)
    graph = calibrate_from_data(graph, effects, outcomes_df)

    # Validate
    report = validate_policy_graph(graph)
    if not report.is_valid:
        console.print(f"[red]Graph validation failed:[/]")
        for error in report.errors:
            console.print(f"  [red]✗[/] {error}")
        raise typer.Exit(code=1)

    if report.warnings:
        for warning in report.warnings:
            console.print(f"  [yellow]⚠[/] {warning}")

    # Compute baseline stats
    numeric_cols = outcomes_df.select_dtypes(include="number").columns.tolist()
    baseline_stats = compute_baseline_stats(outcomes_df, numeric_cols)

    # Build PolicyModel
    model = PolicyModel(
        rules=rules,
        effects=effects,
        outcome_metrics=numeric_cols,
        nodes=list(graph.nodes()),
        edges=graph_to_edge_list(graph),
        source_policy=str(policy),
        created_at=datetime.now(timezone.utc).isoformat(),
        baseline_stats=baseline_stats,
    )

    # Save
    save_model(model, output)
    console.print(f"\n[green]✓[/] Model saved to [bold]{output}[/]")

    # Display summary table
    _display_model_summary(model, report)

    # Visualise
    if show:
        vis_path = render_graph(graph)
        console.print(f"[green]✓[/] Interactive graph → [bold]{vis_path}[/]")
        typer.launch(str(vis_path))


# ── simulate ───────────────────────────────────────────────────────────────────


@app.command()
def simulate(
    model_path: Path = typer.Option(
        ...,
        "--model",
        "-m",
        help="Path to the policy model JSON produced by 'build'.",
        exists=True,
    ),
    change: str = typer.Option(
        ...,
        "--change",
        "-c",
        help=(
            "Natural language description of the rule change to simulate. "
            "Examples: 'increase volume_discount by 50%', 'disable new_customer_offer'"
        ),
    ),
    show: bool = typer.Option(
        False,
        "--show",
        "-s",
        help="Open an interactive graph visualisation of the simulation result.",
    ),
    factor: Optional[float] = typer.Option(
        None,
        "--factor",
        "-f",
        help="Override the parsed change factor with an explicit multiplier.",
    ),
) -> None:
    """Simulate the effect of a policy rule change.

    Loads a model, parses the change description to identify which rule is
    being changed and by how much, then runs a Monte Carlo simulation to
    estimate the impact on each outcome metric with 95% confidence intervals.

    Example:

        policysim simulate --model model.json --change "increase volume_discount by 50%"
    """
    from policysim.graph.builder import load_model
    from policysim.simulation.engine import SimulationEngine
    from policysim.simulation.scenarios import parse_change_description

    model = load_model(model_path)

    # Parse the change description
    try:
        rule_name, change_factor = parse_change_description(change, model)
    except ValueError as exc:
        console.print(f"[red]Could not parse change description:[/] {exc}")
        raise typer.Exit(code=1)

    # Allow explicit factor override
    if factor is not None:
        change_factor = factor
        console.print(f"[dim]Using explicit factor override: {change_factor}[/]")

    console.print(
        f"\n[bold]Simulating:[/] rule=[cyan]{rule_name}[/], "
        f"change_factor=[cyan]{change_factor:.2f}[/]"
    )
    console.print(f"[dim]Description: {change}[/]\n")

    with console.status(f"Running Monte Carlo simulation ({model.mc_runs if hasattr(model, 'mc_runs') else 500} runs)…"):
        from policysim.simulation.engine import SimulationEngine
        engine = SimulationEngine(model)
        result = engine.simulate_rule_change(
            changed_rule=rule_name,
            change_description=change,
            change_factor=change_factor,
        )

    _display_simulation_result(result)

    if show:
        from policysim.causal.builder import build_policy_graph
        from policysim.graph.visualizer import render_graph
        graph = build_policy_graph(model.rules, model.effects)
        vis_path = render_graph(graph)
        console.print(f"\n[green]✓[/] Graph visualisation → [bold]{vis_path}[/]")
        typer.launch(str(vis_path))


# ── what-if ────────────────────────────────────────────────────────────────────


@app.command(name="what-if")
def what_if(
    model_path: Path = typer.Option(
        ...,
        "--model",
        "-m",
        help="Path to the policy model JSON.",
        exists=True,
    ),
) -> None:
    """List all rule changes that can be simulated for a policy model.

    Shows each rule, its trigger condition, and which outcome metrics it
    affects — so you know what questions you can ask with 'simulate'.

    Example:

        policysim what-if --model model.json
    """
    from policysim.graph.builder import load_model
    from policysim.simulation.scenarios import list_scenarios

    model = load_model(model_path)
    scenarios = list_scenarios(model)

    if not scenarios:
        console.print("[yellow]No simulatable rules found in this model.[/]")
        console.print(
            "[dim]Ensure the model has rules with defined causal effects. "
            "Try rebuilding with 'policysim build'.[/]"
        )
        return

    table = Table(
        title=f"[bold]Available Scenarios[/] — {model.source_policy}",
        border_style="cyan",
        show_lines=True,
    )
    table.add_column("ID", style="dim", width=5)
    table.add_column("Rule", style="bold cyan")
    table.add_column("Condition")
    table.add_column("Action")
    table.add_column("Affects", style="green")
    table.add_column("Example Change", style="yellow")

    for s in scenarios:
        table.add_row(
            s["rule_id"],
            s["rule_name"],
            s["condition"],
            s["action"],
            ", ".join(s["affected_outcomes"]),
            s["example_change"],
        )

    console.print(table)
    console.print(
        f"\n[dim]Run a simulation:[/] "
        f"[bold]policysim simulate --model {model_path} "
        f'--change "increase <rule_name> by 50%"[/]'
    )


# ── show ───────────────────────────────────────────────────────────────────────


@app.command()
def show(
    model_path: Path = typer.Option(
        ...,
        "--model",
        "-m",
        help="Path to the policy model JSON.",
        exists=True,
    ),
    visualize: bool = typer.Option(
        False,
        "--visualize",
        "--viz",
        help="Open an interactive graph visualisation.",
    ),
) -> None:
    """Display a summary of a saved policy model.

    Shows rules, causal effects, outcome metrics, and baseline statistics.

    Example:

        policysim show --model model.json
    """
    from policysim.causal.builder import build_policy_graph
    from policysim.causal.validator import validate_policy_graph
    from policysim.graph.builder import load_model

    model = load_model(model_path)
    graph = build_policy_graph(model.rules, model.effects)
    report = validate_policy_graph(graph)

    console.print(
        Panel(
            f"[bold cyan]PolicySim Model[/]\n"
            f"Source: {model.source_policy}\n"
            f"Created: {model.created_at}\n"
            f"Rules: [bold]{len(model.rules)}[/]  |  "
            f"Effects: [bold]{len(model.effects)}[/]  |  "
            f"Outcome Metrics: [bold]{len(model.outcome_metrics)}[/]",
            border_style="cyan",
        )
    )

    # Rules table
    rules_table = Table(title="Policy Rules", border_style="blue")
    rules_table.add_column("ID", style="dim")
    rules_table.add_column("Name", style="bold cyan")
    rules_table.add_column("Condition")
    rules_table.add_column("Action")
    rules_table.add_column("Confidence", justify="right")

    for rule in model.rules:
        conf_colour = "green" if rule.confidence >= 0.7 else ("yellow" if rule.confidence >= 0.4 else "red")
        rules_table.add_row(
            rule.rule_id,
            rule.name,
            rule.condition,
            rule.action,
            f"[{conf_colour}]{rule.confidence:.0%}[/]",
        )
    console.print(rules_table)

    # Effects table
    effects_table = Table(title="Causal Effects", border_style="green")
    effects_table.add_column("Cause", style="bold cyan")
    effects_table.add_column("Direction", justify="center")
    effects_table.add_column("Effect", style="bold green")
    effects_table.add_column("Magnitude", justify="right")

    for eff in model.effects:
        dir_colour = "green" if eff.direction == "INCREASES" else (
            "red" if eff.direction == "DECREASES" else "dim"
        )
        effects_table.add_row(
            eff.cause,
            f"[{dir_colour}]{eff.direction}[/]",
            eff.effect,
            f"{eff.magnitude:.2f}",
        )
    console.print(effects_table)

    # Baseline stats table
    if model.baseline_stats:
        stats_table = Table(title="Baseline Outcome Statistics", border_style="magenta")
        stats_table.add_column("Metric", style="bold")
        stats_table.add_column("Mean", justify="right")
        stats_table.add_column("Std Dev", justify="right")
        stats_table.add_column("Min", justify="right")
        stats_table.add_column("Max", justify="right")

        for metric, stats in model.baseline_stats.items():
            stats_table.add_row(
                metric,
                f"{stats.get('mean', 0):.2f}",
                f"{stats.get('std', 0):.2f}",
                f"{stats.get('min', 0):.2f}",
                f"{stats.get('max', 0):.2f}",
            )
        console.print(stats_table)

    # Validation status
    status = "[green]Valid DAG[/]" if report.is_valid else "[red]Invalid Graph[/]"
    console.print(f"\nGraph: {status} — {report.node_count} nodes, {report.edge_count} edges")

    if visualize:
        from policysim.graph.visualizer import render_graph
        vis_path = render_graph(graph)
        console.print(f"[green]✓[/] Interactive graph → [bold]{vis_path}[/]")
        typer.launch(str(vis_path))


# ── providers ──────────────────────────────────────────────────────────────────


@app.command()
def providers() -> None:
    """List available LLM providers and connection status.

    Shows which provider is currently active, the model being used,
    and a live connectivity check for the active provider.
    """
    from policysim.config import LLMProvider, get_settings

    settings = get_settings()

    table = Table(title="PolicySim — LLM Providers", border_style="cyan")
    table.add_column("Provider", style="bold")
    table.add_column("Active", justify="center")
    table.add_column("Model")
    table.add_column("Status")

    for provider in LLMProvider:
        is_active = provider == settings.llm_provider
        marker = "[green]●[/]" if is_active else "[dim]○[/]"
        model = settings.resolved_model if is_active else "—"
        status = _check_provider_status(provider) if is_active else "[dim]not configured[/]"
        table.add_row(provider.value, marker, model, status)

    console.print(table)
    console.print(
        "\n[dim]Configure via .env or environment variables "
        "(POLICYSIM_LLM_PROVIDER, POLICYSIM_LLM_MODEL)[/]"
    )


# ── serve ───────────────────────────────────────────────────────────────────────


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1", "--host", "-h", help="Listen address."),
    port: int = typer.Option(8000, "--port", "-p", help="Listen port."),
) -> None:
    """Run the PolicySim REST API server.

    Starts a FastAPI server that exposes simulation endpoints at:
      - POST /simulate
      - POST /scenarios
      - GET  /health

    Example:

        policysim serve --port 8000
    """
    import uvicorn

    console.print(
        f"[bold cyan]PolicySim API[/] starting on [bold]http://{host}:{port}[/]\n"
        f"  Docs: http://{host}:{port}/docs"
    )
    uvicorn.run("policysim.api.server:create_app", host=host, port=port, factory=True)


# ── Helper functions ───────────────────────────────────────────────────────────


def _display_model_summary(model: "object", report: "object") -> None:
    """Render a quick model summary table to the console."""
    from policysim.causal.validator import ValidationReport
    from policysim.data.schema import PolicyModel

    assert isinstance(model, PolicyModel)
    assert isinstance(report, ValidationReport)

    table = Table(title="Extracted Policy Rules", border_style="blue")
    table.add_column("ID", style="dim")
    table.add_column("Rule", style="bold cyan")
    table.add_column("Condition")
    table.add_column("Action")
    table.add_column("Confidence", justify="right")
    table.add_column("Affects")

    for rule in model.rules:
        conf_colour = "green" if rule.confidence >= 0.7 else ("yellow" if rule.confidence >= 0.4 else "red")
        table.add_row(
            rule.rule_id,
            rule.name,
            rule.condition[:50] + "…" if len(rule.condition) > 50 else rule.condition,
            rule.action[:40] + "…" if len(rule.action) > 40 else rule.action,
            f"[{conf_colour}]{rule.confidence:.0%}[/]",
            ", ".join(rule.affected_outcomes[:3]),
        )
    console.print(table)

    effects_table = Table(title="Identified Causal Effects", border_style="green")
    effects_table.add_column("Cause", style="bold cyan")
    effects_table.add_column("→", justify="center")
    effects_table.add_column("Effect", style="bold green")
    effects_table.add_column("Direction")
    effects_table.add_column("Magnitude", justify="right")

    for eff in model.effects:
        dir_colour = "green" if eff.direction == "INCREASES" else (
            "red" if eff.direction == "DECREASES" else "dim"
        )
        effects_table.add_row(
            eff.cause,
            "→",
            eff.effect,
            f"[{dir_colour}]{eff.direction}[/]",
            f"{eff.magnitude:.2f}",
        )
    console.print(effects_table)

    status_str = "[green]✓ Valid DAG[/]" if report.is_valid else "[red]✗ Invalid graph[/]"
    console.print(
        f"\n  {status_str} — {report.node_count} nodes, {report.edge_count} edges"
    )


def _display_simulation_result(result: "object") -> None:
    """Render simulation results to the console."""
    from policysim.data.schema import SimulationResult

    assert isinstance(result, SimulationResult)

    console.print(
        Panel(
            result.overall_impact,
            title=f"[bold]Simulation: {result.changed_rule}[/]",
            border_style="cyan",
        )
    )

    table = Table(
        title="Outcome Projections (95% CI)",
        border_style="green",
        show_lines=True,
    )
    table.add_column("Metric", style="bold")
    table.add_column("Baseline", justify="right")
    table.add_column("Simulated", justify="right")
    table.add_column("Delta", justify="right")
    table.add_column("Change %", justify="right")
    table.add_column("95% CI", justify="center")
    table.add_column("Causal Path")

    for outcome in result.scenario_outcomes:
        delta_colour = "green" if outcome.delta > 0 else ("red" if outcome.delta < 0 else "dim")
        pct_str = f"[{delta_colour}]{outcome.delta_pct:+.1f}%[/]"
        delta_str = f"[{delta_colour}]{outcome.delta:+.2f}[/]"
        ci_str = f"[{outcome.confidence_lower:.2f}, {outcome.confidence_upper:.2f}]"
        path_str = " → ".join(outcome.causal_path)

        table.add_row(
            outcome.outcome_name,
            f"{outcome.baseline_value:.2f}",
            f"{outcome.simulated_value:.2f}",
            delta_str,
            pct_str,
            ci_str,
            path_str,
        )

    console.print(table)
    console.print(f"\n[dim]MC runs: {result.mc_runs} | Confidence level: {result.confidence_level:.0%}[/]")

    if result.recommendations:
        console.print("\n[bold]Recommendations:[/]")
        for rec in result.recommendations:
            console.print(f"  [cyan]•[/] {rec}")


def _check_provider_status(provider: "object") -> str:
    """Quick check if a provider is reachable."""
    from policysim.config import LLMProvider

    assert isinstance(provider, LLMProvider)

    if provider == LLMProvider.OLLAMA:
        try:
            import ollama

            ollama.list()
            return "[green]connected[/]"
        except Exception:
            return "[red]not running — install from ollama.com[/]"
    return "[green]configured[/]"


def _mock_rules_and_effects() -> "tuple":
    """Return synthetic rules and effects for testing."""
    from policysim.data.schema import PolicyEffect, PolicyRule

    rules = [
        PolicyRule(
            rule_id="R1",
            name="volume_discount",
            condition="when monthly order value exceeds $500",
            action="apply 10% discount on subsequent orders",
            affected_outcomes=["revenue", "discount_cost", "avg_order_value"],
            confidence=0.9,
            evidence="Volume discount rule from mock.",
        ),
        PolicyRule(
            rule_id="R2",
            name="new_customer_offer",
            condition="when account age is less than 90 days",
            action="apply 15% discount on first three orders",
            affected_outcomes=["new_customers", "churn_rate", "discount_cost"],
            confidence=0.85,
            evidence="New customer offer from mock.",
        ),
        PolicyRule(
            rule_id="R3",
            name="loyalty_tier_pricing",
            condition="when customer has made 10+ purchases",
            action="upgrade to loyalty tier with 5% permanent discount",
            affected_outcomes=["churn_rate", "revenue", "avg_order_value"],
            confidence=0.8,
            evidence="Loyalty tier from mock.",
        ),
    ]

    effects = [
        PolicyEffect(
            cause="volume_discount",
            effect="revenue",
            direction="DECREASES",
            magnitude=0.3,
            evidence="Discounts reduce per-order revenue.",
        ),
        PolicyEffect(
            cause="volume_discount",
            effect="avg_order_value",
            direction="INCREASES",
            magnitude=0.4,
            evidence="Customers order more to reach the threshold.",
        ),
        PolicyEffect(
            cause="volume_discount",
            effect="discount_cost",
            direction="INCREASES",
            magnitude=0.5,
            evidence="More discounts increase total discount expenditure.",
        ),
        PolicyEffect(
            cause="new_customer_offer",
            effect="new_customers",
            direction="INCREASES",
            magnitude=0.6,
            evidence="Offer attracts new sign-ups.",
        ),
        PolicyEffect(
            cause="new_customer_offer",
            effect="churn_rate",
            direction="DECREASES",
            magnitude=0.2,
            evidence="Early discounts improve initial retention.",
        ),
        PolicyEffect(
            cause="new_customer_offer",
            effect="discount_cost",
            direction="INCREASES",
            magnitude=0.4,
            evidence="New customer discounts increase overall discount spend.",
        ),
        PolicyEffect(
            cause="loyalty_tier_pricing",
            effect="churn_rate",
            direction="DECREASES",
            magnitude=0.5,
            evidence="Loyalty rewards reduce churn significantly.",
        ),
        PolicyEffect(
            cause="loyalty_tier_pricing",
            effect="avg_order_value",
            direction="INCREASES",
            magnitude=0.3,
            evidence="Loyal customers order more frequently.",
        ),
    ]

    return rules, effects
