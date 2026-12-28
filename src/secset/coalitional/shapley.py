"""Exact Shapley values for small network security games (KAN-33)."""
from collections.abc import Callable
from math import comb, fsum
from typing import Any

import networkx as nx


def exact_shapley(
    G: nx.Graph,
    char_func: Callable[[nx.Graph, set[Any]], float],
    max_n: int = 18,
) -> dict[Any, float]:
    """Average marginal contributions over all predecessor coalitions.

    Bit i identifies the i-th node in graph iteration order. Each coalition
    is evaluated once. The result uses the original labels. Use functools.partial
    to bind parameters such as alpha. Enumeration is exact up to float rounding.

    Cost: 2**n score evaluations, O(n * 2**n) additional time and O(2**n)
    storage. The size guard runs before the exponential allocation.
    """
    if G.is_directed():
        raise ValueError("Expected an undirected graph")
    n = len(G)
    if n > max_n:
        raise ValueError(f"Exact Shapley requires n <= max_n={max_n}, got {n}")
    if not n:
        return {}

    nodes = tuple(G)
    size = 1 << n
    scores = [0.0] * size
    for mask in range(size):
        coalition = {node for i, node in enumerate(nodes) if mask & (1 << i)}
        scores[mask] = float(char_func(G, coalition))

    # k!(n-k-1)! / n! = 1 / (n * binom(n-1, k)).
    weights = [1 / (n * comb(n - 1, k)) for k in range(n)]
    result = {}
    for i, node in enumerate(nodes):
        bit = 1 << i
        result[node] = fsum(
            weights[mask.bit_count()] * (scores[mask | bit] - scores[mask])
            for mask in range(size)
            if not (mask & bit)
        )
    return result
