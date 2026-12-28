"""Direct coalition scores for undirected network security games (KAN-32).

All scores use the same signature. Only v2 charges alpha per selected node.
We report raw coverage, including already secure isolated nodes. To normalize
a game, subtract its empty-coalition score. Marginal contributions are unchanged.
"""
from collections.abc import Set
from math import isfinite
from typing import Any

import networkx as nx

from secset.cover import is_cover


def _validate(G: nx.Graph, C: Set[Any]) -> None:
    if G.is_directed():
        raise ValueError("Expected an undirected graph")
    if any(i not in G for i in C):
        raise ValueError("Coalition contains a node outside the graph")


def v1(G: nx.Graph, C: Set[Any], alpha: float = 0.5) -> float:
    """Count each edge touched by the coalition exactly once."""
    _validate(G, C)
    return float(sum(u in C or v in C for u, v in G.edges()))


def v2(G: nx.Graph, C: Set[Any], alpha: float = 0.5) -> float:
    """Return the number of covered edges minus the total security cost."""
    if not isfinite(alpha) or alpha < 0:
        raise ValueError("alpha must be finite and nonnegative")
    return v1(G, C) - alpha * len(C)


def v3(G: nx.Graph, C: Set[Any], alpha: float = 0.5) -> float:
    """Fraction selected or surrounded by selected nodes, zero for no nodes."""
    _validate(G, C)
    if len(G) == 0:
        return 0.0
    secure = sum(i in C or all(j in C for j in G[i]) for i in G)
    return secure / len(G)


def v4(G: nx.Graph, C: Set[Any], alpha: float = 0.5) -> float:
    """Return 1 for full edge coverage, including graphs with no edges."""
    _validate(G, C)
    return float(is_cover(G, C))


CHAR_FUNCS = {"v1": v1, "v2": v2, "v3": v3, "v4": v4}
