"""Independent checks for KAN-33."""
from functools import partial
from itertools import permutations
from math import factorial, fsum

import networkx as nx
import pytest

from secset.coalitional.charfuncs import CHAR_FUNCS, v1, v2, v3, v4
from secset.coalitional.shapley import exact_shapley


@pytest.mark.parametrize("score, expected", [
    (v1, (0.5, 1, 0.5)),
    (v2, (0, 0.5, 0)),
    (v3, (2 / 9, 5 / 9, 2 / 9)),
    (v4, (1 / 6, 2 / 3, 1 / 6)),
])
def test_three_node_path(score, expected):
    G = nx.path_graph(list("ABC"))
    assert exact_shapley(G, score) == pytest.approx(dict(zip("ABC", expected)))


@pytest.mark.parametrize("score", CHAR_FUNCS.values())
def test_permutations_and_efficiency(score):
    G = nx.Graph()
    G.add_edges_from([("hub", 5), ("hub", ("x", 2)), (5, "tail")])
    G.add_node("isolated")
    phi = exact_shapley(G, score)
    reference = dict.fromkeys(G, 0.0)
    for order in permutations(G):
        C = set()
        for i in order:
            reference[i] += (score(G, C | {i}) - score(G, C)) / factorial(len(G))
            C.add(i)
    assert phi == pytest.approx(reference)
    assert fsum(phi.values()) == pytest.approx(score(G, set(G)) - score(G, set()))


def test_degree_formula_and_cost():
    G = nx.star_graph(5)
    assert exact_shapley(G, v1) == pytest.approx({i: G.degree[i] / 2 for i in G})
    assert exact_shapley(G, partial(v2, alpha=1.25)) == pytest.approx(
        {i: G.degree[i] / 2 - 1.25 for i in G}
    )


def test_empty_and_constant_games():
    assert exact_shapley(nx.Graph(), v4) == {}
    for score in (v3, v4):
        assert exact_shapley(nx.empty_graph(3), score) == {0: 0, 1: 0, 2: 0}


def test_single_evaluation_per_coalition():
    seen = set()

    def score(G, C):
        assert C <= set(G) and frozenset(C) not in seen
        seen.add(frozenset(C))
        return len(C)

    assert exact_shapley(nx.path_graph(5), score) == pytest.approx(dict.fromkeys(range(5), 1))
    assert len(seen) == 32


def test_size_guard_and_directed_graph():
    with pytest.raises(ValueError, match="max_n"):
        exact_shapley(nx.empty_graph(19), v1)
    with pytest.raises(ValueError, match="max_n"):
        exact_shapley(nx.empty_graph(4), v1, max_n=3)
    with pytest.raises(ValueError, match="undirected"):
        exact_shapley(nx.DiGraph(), v1)
