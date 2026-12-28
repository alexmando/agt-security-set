"""Regression checks for the four KAN-32 scores."""
from itertools import combinations

import networkx as nx
import pytest

from secset.coalitional.charfuncs import CHAR_FUNCS, v1, v2, v3, v4


@pytest.mark.parametrize("members, expected", [
    ("",    (0, 0,   0,     0)),
    ("A",   (1, 0.5, 1 / 3, 0)),
    ("B",   (2, 1.5, 1,     1)),
    ("C",   (1, 0.5, 1 / 3, 0)),
    ("AB",  (2, 1,   1,     1)),
    ("AC",  (2, 1,   1,     1)),
    ("BC",  (2, 1,   1,     1)),
    ("ABC", (2, 0.5, 1,     1)),
])
def test_three_node_path(members, expected):
    G = nx.path_graph(list("ABC"))
    C = set(members)
    for name, score in zip(("v1", "v2", "v3", "v4"), expected):
        value = CHAR_FUNCS[name](G, C, alpha=0.5)
        assert isinstance(value, float)
        assert value == pytest.approx(score)


def test_disconnected_graph_with_mixed_labels():
    G = nx.Graph()
    G.add_edges_from([(1, "a"), (("x", 2), 3)])
    G.add_node("isolated")
    C = frozenset({1, ("x", 2)})
    assert v1(G, C) == 2
    assert v2(G, C, alpha=2) == -2
    assert v3(G, set()) == pytest.approx(1 / 5)
    assert v3(G, C) == v4(G, C) == 1


def test_empty_and_edgeless_graphs():
    for n in (0, 3):
        G = nx.empty_graph(n)
        assert v1(G, set()) == v2(G, set()) == 0
        assert v3(G, set()) == float(n > 0)
        assert v4(G, set()) == 1


def test_invalid_inputs():
    for score in (v1, v2, v3, v4):
        with pytest.raises(ValueError):
            score(nx.DiGraph(), set())
        with pytest.raises(ValueError):
            score(nx.Graph(), {1})
    for cost in (-1, float("inf"), float("nan")):
        with pytest.raises(ValueError):
            v2(nx.Graph(), set(), cost)


def test_all_four_node_graphs():
    """Check all 64 simple graphs and all 16 coalitions on four nodes."""
    edges = list(combinations(range(4), 2))
    for mask in range(64):
        G = nx.empty_graph(4)
        G.add_edges_from(e for k, e in enumerate(edges) if mask & (1 << k))
        for selection in range(16):
            C = {i for i in G if selection & (1 << i)}
            uncovered = G.subgraph(set(G) - C)
            missing = uncovered.number_of_edges()
            unsafe = sum(d > 0 for _, d in uncovered.degree())
            assert v1(G, C) == G.number_of_edges() - missing
            assert v2(G, C) == v1(G, C) - 0.5 * len(C)
            assert v3(G, C) == 1 - unsafe / 4
            assert v4(G, C) == float(missing == 0)
