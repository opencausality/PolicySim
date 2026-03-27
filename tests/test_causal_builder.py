"""Tests for the policy causal graph builder."""

from __future__ import annotations

import networkx as nx
import pytest

from policysim.causal.builder import build_policy_graph
from policysim.data.schema import PolicyEffect, PolicyModel, PolicyRule


class TestBuildPolicyGraph:
    def test_returns_directed_graph(self, sample_policy_model: PolicyModel) -> None:
        """build_policy_graph returns a NetworkX DiGraph."""
        graph = build_policy_graph(sample_policy_model)
        assert isinstance(graph, nx.DiGraph)

    def test_nodes_include_rules_and_outcomes(self, sample_policy_model: PolicyModel) -> None:
        """Graph contains both rule nodes and outcome metric nodes."""
        graph = build_policy_graph(sample_policy_model)
        for rule in sample_policy_model.rules:
            assert rule.name in graph.nodes
        for metric in sample_policy_model.outcome_metrics:
            assert metric in graph.nodes

    def test_edges_reflect_effects(self, sample_policy_model: PolicyModel) -> None:
        """Every PolicyEffect is represented as an edge in the graph."""
        graph = build_policy_graph(sample_policy_model)
        for effect in sample_policy_model.effects:
            assert graph.has_edge(effect.cause, effect.effect), (
                f"Expected edge {effect.cause} → {effect.effect}"
            )

    def test_edge_has_magnitude_attribute(self, sample_policy_model: PolicyModel) -> None:
        """Edges carry a 'magnitude' attribute."""
        graph = build_policy_graph(sample_policy_model)
        for u, v, data in graph.edges(data=True):
            assert "magnitude" in data, f"Edge {u} → {v} missing 'magnitude'"
            assert 0.0 <= data["magnitude"] <= 1.0

    def test_graph_is_acyclic(self, sample_policy_model: PolicyModel) -> None:
        """Policy graph must be a DAG (no cycles)."""
        graph = build_policy_graph(sample_policy_model)
        assert nx.is_directed_acyclic_graph(graph), "Policy graph contains a cycle"
