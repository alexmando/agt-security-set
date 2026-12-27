"""Synthetic networks and reversible indexing."""
from typing import Any
import networkx as nx
import numpy as np


def relabel_to_int(G: nx.Graph) -> tuple[nx.Graph, list[Any], dict[Any, int]]:
    """Return a copy indexed in node iteration order and both mappings."""
    labels = list(G)
    index = {v: i for i, v in enumerate(labels)}
    return nx.relabel_nodes(G, index, copy=True), labels, index


def restore_labels(S_int: set[int], idx_to_node: list[Any]) -> set[Any]:
    """Map a subset back, rejecting negative and out-of-range indices."""
    if any(not 0 <= i < len(idx_to_node) for i in S_int):
        raise IndexError("Unknown node index")
    return {idx_to_node[i] for i in S_int}


def generate_graph(kind: str, n: int, *, seed: int | None = None,
                   rng: np.random.Generator | None = None, d: int = 3,
                   k: int = 4, m: int = 2, p: float = 0.1,
                   rows: int | None = None, left: int | None = None) -> nx.Graph:
    """Build a simple undirected graph with n total vertices.

    Grid labels remain tuples. Use rows dividing n, or left for bipartite size.
    For ER, k controls edge probability k/n. WS uses even degree k.
    """
    if n < 1:
        raise ValueError("Use n >= 1 for synthetic experiments")
    if seed is not None and rng is not None:
        raise ValueError("Pass seed or rng, not both")
    if rng is None:
        rng = np.random.default_rng(seed)
    match kind:
        case "star":
            return nx.star_graph(n - 1)
        case "clique":
            return nx.complete_graph(n)
        case "path":
            return nx.path_graph(n)
        case "grid":
            if not rows or rows < 1 or n % rows:
                raise ValueError("rows must be a positive divisor of n")
            return nx.grid_2d_graph(rows, n // rows)
        case "bipartite":
            if left is None or not 0 < left < n:
                raise ValueError("Require 0 < left < n")
            return nx.complete_bipartite_graph(left, n - left)

    s = int(rng.integers(0, 2**32))
    match kind:
        case "regular":
            return nx.random_regular_graph(d, n, seed=s)
        case "er":
            if not 0 <= k <= n:
                raise ValueError("Require 0 <= k <= n")
            return nx.gnp_random_graph(n, k / n, seed=s)
        case "ba":
            return nx.barabasi_albert_graph(n, m, seed=s)
        case "ws":
            if k % 2 or not 0 < k < n or not 0 <= p <= 1:
                raise ValueError("Require positive even k < n and 0 <= p <= 1")
            return nx.watts_strogatz_graph(n, k, p, seed=s)
        case "tree":
            return nx.random_labeled_tree(n, seed=s)
        case _:
            raise ValueError(f"Unknown graph family: {kind}")
