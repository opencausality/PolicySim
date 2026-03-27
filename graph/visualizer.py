"""Graph visualisation for PolicySim.

Renders the causal policy graph as an interactive HTML file using pyvis,
with rule nodes coloured blue and outcome nodes coloured green.

Falls back to a matplotlib static rendering if pyvis is unavailable.
"""

from __future__ import annotations

import logging
from pathlib import Path

import networkx as nx

logger = logging.getLogger("policysim.graph.visualizer")

# ── Colour scheme ─────────────────────────────────────────────────────────────

RULE_NODE_COLOR = "#4A90D9"       # blue
OUTCOME_NODE_COLOR = "#5CB85C"    # green
RULE_NODE_SHAPE = "box"
OUTCOME_NODE_SHAPE = "ellipse"
POSITIVE_EDGE_COLOR = "#27AE60"   # green for INCREASES
NEGATIVE_EDGE_COLOR = "#E74C3C"   # red for DECREASES
NEUTRAL_EDGE_COLOR = "#95A5A6"    # grey for NEUTRAL


def render_graph(
    graph: nx.DiGraph,
    output_path: str | Path = "policysim_graph.html",
    *,
    title: str = "PolicySim Causal Graph",
    height: str = "750px",
    width: str = "100%",
) -> Path:
    """Render the causal graph as an interactive HTML file via pyvis.

    Rule nodes are shown in blue, outcome metric nodes in green.
    Edges are coloured green (INCREASES) or red (DECREASES) and
    labelled with their magnitude.

    Parameters
    ----------
    graph:
        The causal DAG to render.
    output_path:
        Path where the HTML file will be written.
    title:
        Title displayed at the top of the visualisation.
    height:
        CSS height of the graph canvas.
    width:
        CSS width of the graph canvas.

    Returns
    -------
    Path
        The path to the written HTML file.
    """
    output_path = Path(output_path)

    try:
        from pyvis.network import Network
        return _render_pyvis(graph, output_path, title, height, width)
    except ImportError:
        logger.warning("pyvis not installed — falling back to matplotlib rendering")
        return _render_matplotlib(graph, output_path)


def _render_pyvis(
    graph: nx.DiGraph,
    output_path: Path,
    title: str,
    height: str,
    width: str,
) -> Path:
    """Render using pyvis for an interactive HTML visualisation."""
    from pyvis.network import Network

    net = Network(
        height=height,
        width=width,
        directed=True,
        notebook=False,
        bgcolor="#1a1a2e",
        font_color="#ffffff",
    )
    net.heading = title

    # Physics options for a nice layout
    net.set_options("""
    {
      "physics": {
        "enabled": true,
        "barnesHut": {
          "gravitationalConstant": -8000,
          "centralGravity": 0.3,
          "springLength": 200
        }
      },
      "edges": {
        "smooth": {"type": "cubicBezier"},
        "arrows": {"to": {"enabled": true, "scaleFactor": 1.2}}
      }
    }
    """)

    # Add nodes
    for node, data in graph.nodes(data=True):
        node_type = data.get("node_type", "outcome")
        is_rule = node_type == "rule"

        label = node.replace("_", " ").title()
        net.add_node(
            node,
            label=label,
            color=RULE_NODE_COLOR if is_rule else OUTCOME_NODE_COLOR,
            shape=RULE_NODE_SHAPE if is_rule else OUTCOME_NODE_SHAPE,
            size=25 if is_rule else 20,
            title=_node_tooltip(node, data),
            font={"size": 14, "color": "#ffffff"},
        )

    # Add edges
    for u, v, data in graph.edges(data=True):
        weight = data.get("weight", 0.0)
        direction = data.get("direction", "NEUTRAL")
        magnitude = abs(data.get("magnitude", abs(weight)))
        evidence = data.get("evidence", "")

        if direction == "INCREASES":
            color = POSITIVE_EDGE_COLOR
            label = f"+{magnitude:.2f}"
        elif direction == "DECREASES":
            color = NEGATIVE_EDGE_COLOR
            label = f"-{magnitude:.2f}"
        else:
            color = NEUTRAL_EDGE_COLOR
            label = f"~{magnitude:.2f}"

        edge_width = max(1.0, magnitude * 5.0)
        tooltip = f"{direction} | magnitude={magnitude:.2f}"
        if evidence:
            tooltip += f"\n{evidence[:120]}"

        net.add_edge(
            u, v,
            color=color,
            width=edge_width,
            label=label,
            title=tooltip,
            font={"size": 11},
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    net.write_html(str(output_path))
    logger.info("Interactive graph written to %s", output_path)
    return output_path


def _render_matplotlib(graph: nx.DiGraph, output_path: Path) -> Path:
    """Fallback: render a static PNG using matplotlib."""
    import matplotlib.pyplot as plt

    output_path = output_path.with_suffix(".png")

    fig, ax = plt.subplots(figsize=(14, 9))
    ax.set_facecolor("#1a1a2e")
    fig.patch.set_facecolor("#1a1a2e")

    pos = nx.spring_layout(graph, k=2.0, seed=42)

    rule_nodes = [n for n, d in graph.nodes(data=True) if d.get("node_type") == "rule"]
    outcome_nodes = [n for n, d in graph.nodes(data=True) if d.get("node_type") != "rule"]

    nx.draw_networkx_nodes(
        graph, pos, nodelist=rule_nodes,
        node_color=RULE_NODE_COLOR, node_size=1800, ax=ax,
    )
    nx.draw_networkx_nodes(
        graph, pos, nodelist=outcome_nodes,
        node_color=OUTCOME_NODE_COLOR, node_size=1400, ax=ax,
    )

    pos_edges = [(u, v) for u, v, d in graph.edges(data=True) if d.get("weight", 0) >= 0]
    neg_edges = [(u, v) for u, v, d in graph.edges(data=True) if d.get("weight", 0) < 0]

    nx.draw_networkx_edges(
        graph, pos, edgelist=pos_edges,
        edge_color=POSITIVE_EDGE_COLOR, arrows=True, arrowsize=20,
        connectionstyle="arc3,rad=0.1", ax=ax,
    )
    nx.draw_networkx_edges(
        graph, pos, edgelist=neg_edges,
        edge_color=NEGATIVE_EDGE_COLOR, arrows=True, arrowsize=20,
        connectionstyle="arc3,rad=0.1", ax=ax,
    )

    labels = {n: n.replace("_", "\n") for n in graph.nodes()}
    nx.draw_networkx_labels(graph, pos, labels, font_color="white", font_size=9, ax=ax)

    plt.title("PolicySim Causal Graph", color="white", fontsize=14)
    plt.axis("off")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(output_path), dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)

    logger.info("Static graph image written to %s", output_path)
    return output_path


def _node_tooltip(node: str, data: dict) -> str:
    """Build an HTML tooltip string for a node."""
    node_type = data.get("node_type", "outcome")
    lines = [f"<b>{node}</b>", f"Type: {node_type}"]
    if "condition" in data:
        lines.append(f"Condition: {data['condition']}")
    if "action" in data:
        lines.append(f"Action: {data['action']}")
    if "confidence" in data:
        lines.append(f"Confidence: {data['confidence']:.0%}")
    return "<br>".join(lines)
