"""Linear-time checks and pruning on undirected networks."""
from collections.abc import Iterable
from typing import Any

import networkx as nx
import numpy as np


def is_cover(G: nx.Graph, S: set[Any]) -> bool:
    """Require S to be a subset of V and to touch every edge."""
    if G.is_directed():
        raise ValueError("Expected an undirected graph")
    return all(i in G for i in S) and all(u in S or v in S for u, v in G.edges())


def _necessary(G, S, i):
    # A self-loop forces its endpoint into every cover.
    return any(j == i or j not in S for j in G[i])


def is_minimal(G: nx.Graph, S: set[Any]) -> bool:
    """Each selected node must have an edge that only it covers."""
    return is_cover(G, S) and all(_necessary(G, S, i) for i in S)


def prune_to_minimal(G: nx.Graph, S: set[Any], order: Iterable[Any] | None = None,
                     rng: np.random.Generator | None = None) -> set[Any]:
    """Prune a copy in one pass. Explicit order must permute S.

    By default follow graph insertion order. Supplying rng shuffles that order.
    Once an edge needs i, deleting other vertices cannot change that fact.
    """
    if not is_cover(G, S):
        raise ValueError("Pruning requires a valid cover")
    if order is not None and rng is not None:
        raise ValueError("Choose either order or rng")
    nodes = list(order) if order is not None else [i for i in G if i in S]
    if len(nodes) != len(S) or set(nodes) != S:
        raise ValueError("order must contain each selected node exactly once")
    if rng is not None:
        rng.shuffle(nodes)
    kept = set(S)
    for i in nodes:
        if not _necessary(G, kept, i):
            kept.remove(i)
    return kept
