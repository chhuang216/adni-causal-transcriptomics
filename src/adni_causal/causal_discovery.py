"""Constraint-based causal graph discovery (PC and FCI)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from causallearn.search.ConstraintBased.FCI import fci
from causallearn.search.ConstraintBased.PC import pc

from .config import FCI_ALPHA, FIGURE_DPI, PC_ALPHA, RANDOM_STATE
from .data import pretty_gene_label

OUTCOME_COLUMN = "DX_binary"


def _prepare_discovery_matrix(
    data: pd.DataFrame,
    gene_names: list[str],
) -> tuple[pd.DataFrame, np.ndarray]:
    if OUTCOME_COLUMN not in data.columns:
        raise ValueError(f"Discovery frame must include '{OUTCOME_COLUMN}'.")

    subset = data[gene_names + [OUTCOME_COLUMN]].copy()
    subset = subset.apply(pd.to_numeric, errors="coerce").dropna()
    return subset, subset.values.astype(float)


def _node_label(column: str, mapping: dict[str, str]) -> str:
    if column == OUTCOME_COLUMN:
        return "AD diagnosis\n(DX)"
    return pretty_gene_label(column, mapping)


def _graph_from_algorithm(
    graph_matrix,
    columns: list[str],
    mapping: dict[str, str],
) -> nx.DiGraph:
    graph = nx.DiGraph()
    for i in range(len(columns)):
        for j in range(len(columns)):
            if graph_matrix.graph[i][j] == 1:
                src = _node_label(columns[i], mapping)
                tgt = _node_label(columns[j], mapping)
                graph.add_edge(src, tgt)
    return graph


def run_pc(
    data: pd.DataFrame,
    gene_names: list[str],
    mapping: dict[str, str],
    alpha: float = PC_ALPHA,
) -> tuple[nx.DiGraph, pd.DataFrame]:
    subset, array = _prepare_discovery_matrix(data, gene_names)
    pc_graph = pc(array, alpha=alpha)
    return _graph_from_algorithm(pc_graph.G, subset.columns.tolist(), mapping), subset


def run_fci(
    data: pd.DataFrame,
    gene_names: list[str],
    mapping: dict[str, str],
    alpha: float = FCI_ALPHA,
) -> tuple[nx.DiGraph, pd.DataFrame]:
    subset, array = _prepare_discovery_matrix(data, gene_names)
    fci_result = fci(array, alpha=alpha)
    fci_graph = fci_result[0] if isinstance(fci_result, tuple) else fci_result
    graph_matrix = fci_graph.G if hasattr(fci_graph, "G") else fci_graph
    return _graph_from_algorithm(graph_matrix, subset.columns.tolist(), mapping), subset


def plot_directed_graph(
    graph: nx.DiGraph,
    title: str,
    output_path,
) -> None:
    pos = nx.spring_layout(graph, seed=RANDOM_STATE, k=0.28)
    plt.figure(figsize=(8, 6))
    nx.draw_networkx_nodes(graph, pos, node_color="#ADD8E6", node_size=500)
    nx.draw_networkx_edges(graph, pos, edge_color="black", arrows=True, arrowsize=15, alpha=0.4)
    nx.draw_networkx_labels(graph, pos, font_size=6)
    plt.title(title, fontsize=10, pad=10)
    plt.tight_layout()
    plt.savefig(output_path, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close()


def plot_graph_comparison(
    graph_pc: nx.DiGraph,
    graph_fci: nx.DiGraph,
    output_path,
) -> dict[str, float]:
    compare = nx.DiGraph()
    edges_pc = set(graph_pc.edges())
    edges_fci = set(graph_fci.edges())

    for edge in edges_pc & edges_fci:
        compare.add_edge(*edge, color="black")
    for edge in edges_pc - edges_fci:
        compare.add_edge(*edge, color="#2ca02c")
    for edge in edges_fci - edges_pc:
        compare.add_edge(*edge, color="#d62728")

    pos = nx.spring_layout(compare, seed=RANDOM_STATE, k=0.28)
    edge_colors = [compare[u][v]["color"] for u, v in compare.edges()]
    plt.figure(figsize=(10, 8))
    nx.draw_networkx_nodes(compare, pos, node_color="#ADD8E6", node_size=500)
    nx.draw_networkx_edges(compare, pos, edge_color=edge_colors, arrows=True, arrowsize=15, alpha=0.4)
    nx.draw_networkx_labels(compare, pos, font_size=6)
    plt.title("Comparison of PC and FCI Graphs", fontsize=10, pad=10)
    plt.tight_layout()
    plt.savefig(output_path, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close()

    shared = len(edges_pc & edges_fci)
    return {
        "pc_edges": len(edges_pc),
        "fci_edges": len(edges_fci),
        "shared_edges": shared,
        "overlap_pct": round(100 * shared / max(len(edges_pc), 1), 1),
    }
