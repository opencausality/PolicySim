"""NetworkX graph persistence helpers for PolicySim.

Provides save/load round-trips for ``PolicyModel`` objects, and utilities
to reconstruct a ``nx.DiGraph`` from a serialised model.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import networkx as nx

from policysim.data.schema import PolicyModel

logger = logging.getLogger("policysim.graph")


def save_model(model: PolicyModel, path: Path) -> None:
    """Serialise a ``PolicyModel`` to a JSON file.

    Parameters
    ----------
    model:
        The policy model to save.
    path:
        Destination file path (will be created or overwritten).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    json_str = model.model_dump_json(indent=2)
    path.write_text(json_str, encoding="utf-8")
    logger.info("Model saved to %s", path)


def load_model(path: Path) -> PolicyModel:
    """Load a ``PolicyModel`` from a JSON file.

    Parameters
    ----------
    path:
        Path to the JSON file produced by ``save_model``.

    Returns
    -------
    PolicyModel
        The deserialised model.

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    ValueError
        If the file content cannot be parsed as a valid ``PolicyModel``.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {path}")

    try:
        raw = path.read_text(encoding="utf-8")
        model = PolicyModel.model_validate_json(raw)
    except Exception as exc:
        raise ValueError(f"Failed to load model from '{path}': {exc}") from exc

    logger.info(
        "Model loaded from %s (%d rules, %d effects)",
        path,
        len(model.rules),
        len(model.effects),
    )
    return model


def model_to_graph(model: PolicyModel) -> nx.DiGraph:
    """Reconstruct a ``nx.DiGraph`` from a serialised ``PolicyModel``.

    Parameters
    ----------
    model:
        The policy model.

    Returns
    -------
    nx.DiGraph
        The causal DAG with node and edge attributes restored.
    """
    graph = nx.DiGraph()

    # Restore nodes
    for node_name in model.nodes:
        # Determine node type from rules list
        rule_names = {r.name for r in model.rules}
        node_type = "rule" if node_name in rule_names else "outcome"
        graph.add_node(node_name, node_type=node_type)

    # Restore edges
    for edge_dict in model.edges:
        source = edge_dict.get("source", "")
        target = edge_dict.get("target", "")
        if source and target:
            graph.add_edge(
                source,
                target,
                weight=edge_dict.get("weight", 0.0),
                direction=edge_dict.get("direction", "NEUTRAL"),
                magnitude=edge_dict.get("magnitude", 0.0),
            )

    logger.debug(
        "Reconstructed graph from model: %d nodes, %d edges",
        graph.number_of_nodes(),
        graph.number_of_edges(),
    )
    return graph


def graph_to_edge_list(graph: nx.DiGraph) -> list[dict]:
    """Convert a ``nx.DiGraph`` to a serialisable edge list.

    Parameters
    ----------
    graph:
        The causal DAG.

    Returns
    -------
    list[dict]
        Each entry has keys: ``source``, ``target``, ``weight``,
        ``direction``, ``magnitude``.
    """
    edges = []
    for u, v, data in graph.edges(data=True):
        edges.append(
            {
                "source": u,
                "target": v,
                "weight": data.get("weight", 0.0),
                "direction": data.get("direction", "NEUTRAL"),
                "magnitude": data.get("magnitude", 0.0),
                "evidence": data.get("evidence", ""),
            }
        )
    return edges
