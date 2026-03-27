"""Tests for the SimulationEngine."""

from __future__ import annotations

import pytest

from policysim.data.schema import PolicyModel, ScenarioOutcome, SimulationResult
from policysim.simulation.engine import SimulationEngine


class TestSimulationEngine:
    def test_returns_simulation_result(self, sample_policy_model: PolicyModel) -> None:
        """simulate_rule_change returns a SimulationResult."""
        engine = SimulationEngine(sample_policy_model)
        result = engine.simulate_rule_change(
            changed_rule="volume_discount",
            change_description="Increase discount from 10% to 15%",
            change_factor=1.5,
        )
        assert isinstance(result, SimulationResult)

    def test_result_contains_scenario_outcomes(self, sample_policy_model: PolicyModel) -> None:
        """Result includes at least one ScenarioOutcome."""
        engine = SimulationEngine(sample_policy_model)
        result = engine.simulate_rule_change(
            changed_rule="volume_discount",
            change_description="Test change",
            change_factor=1.2,
        )
        assert len(result.scenario_outcomes) >= 1

    def test_scenario_outcome_structure(self, sample_policy_model: PolicyModel) -> None:
        """Each ScenarioOutcome has required fields."""
        engine = SimulationEngine(sample_policy_model)
        result = engine.simulate_rule_change(
            changed_rule="volume_discount",
            change_description="Test change",
            change_factor=1.0,
        )
        for outcome in result.scenario_outcomes:
            assert isinstance(outcome, ScenarioOutcome)
            assert outcome.confidence_lower <= outcome.simulated_value <= outcome.confidence_upper

    def test_change_factor_1_minimal_delta(self, sample_policy_model: PolicyModel) -> None:
        """Change factor of 1.0 (no change) should produce near-zero deltas."""
        engine = SimulationEngine(sample_policy_model)
        result = engine.simulate_rule_change(
            changed_rule="volume_discount",
            change_description="No change",
            change_factor=1.0,
        )
        for outcome in result.scenario_outcomes:
            assert abs(outcome.delta_pct) < 5.0, (
                f"Expected minimal delta for change_factor=1.0, got {outcome.delta_pct:.2%}"
            )

    def test_unknown_rule_raises(self, sample_policy_model: PolicyModel) -> None:
        """Simulating a rule not in the model raises an error."""
        from policysim.exceptions import SimulationError

        engine = SimulationEngine(sample_policy_model)
        with pytest.raises((SimulationError, Exception)):
            engine.simulate_rule_change(
                changed_rule="NONEXISTENT_RULE",
                change_description="...",
                change_factor=1.5,
            )

    def test_result_has_recommendations(self, sample_policy_model: PolicyModel) -> None:
        """Simulation result includes at least one recommendation."""
        engine = SimulationEngine(sample_policy_model)
        result = engine.simulate_rule_change(
            changed_rule="volume_discount",
            change_description="Test",
            change_factor=1.3,
        )
        assert len(result.recommendations) >= 1

    def test_mc_runs_recorded(self, sample_policy_model: PolicyModel) -> None:
        """Result records the number of Monte Carlo runs used."""
        engine = SimulationEngine(sample_policy_model)
        result = engine.simulate_rule_change(
            changed_rule="volume_discount",
            change_description="Test",
            change_factor=1.1,
        )
        assert result.mc_runs > 0
