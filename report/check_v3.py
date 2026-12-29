"""Reproduce the Section 4 identity check from the repository root."""
from itertools import combinations
from math import fsum

import networkx as nx

from secset.coalitional.charfuncs import v3
from secset.coalitional.shapley import exact_shapley


def local_scores(G):
    n = len(G)
    d = dict(G.degree())
    return {
        i: (d[i] / (d[i] + 1) + fsum(1 / (d[j] * (d[j] + 1)) for j in G[i])) / n
        for i in G
    }


def main():
    graphs = scores = 0
    worst = 0.0
    for n in range(1, 6):
        edges = list(combinations(range(n), 2))
        for mask in range(1 << len(edges)):
            G = nx.empty_graph(n)
            G.add_edges_from(e for k, e in enumerate(edges) if mask & (1 << k))
            phi = exact_shapley(G, v3)
            local = local_scores(G)
            graphs += 1
            scores += n
            for i in G:
                error = abs(phi[i] - local[i])
                if not error <= 1e-12:
                    raise AssertionError((n, mask, i, phi[i], local[i]))
                worst = max(worst, error)
    print(f"{graphs} graphs, {scores} scores, maximum absolute error {worst:.3g}")


if __name__ == "__main__":
    main()
