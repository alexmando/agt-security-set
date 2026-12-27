from itertools import combinations
from uuid import UUID
import networkx as nx
import numpy as np
import pytest
from hypothesis import given, settings, strategies as st
from secset.cover import is_cover, is_minimal, prune_to_minimal


@settings(max_examples=300, deadline=None)
@given(st.integers(0, 14), st.integers(0, 2**32-1), st.integers(0, 10))
def test_pruning(n, seed, density):
    G = nx.gnp_random_graph(n, density / 10, seed=seed)
    full = set(G)
    S = prune_to_minimal(G, full, rng=np.random.default_rng(seed))
    assert full == set(G)
    assert S == prune_to_minimal(G, full, rng=np.random.default_rng(seed))
    assert is_cover(G, S) and is_minimal(G, S)
    assert not S.intersection(nx.isolates(G))
    assert all(not is_cover(G, S - {v}) for v in S)


def test_exhaustive_four_nodes():
    edges = list(combinations(range(4), 2))
    for mask in range(64):
        G = nx.empty_graph(4)
        G.add_edges_from(e for i, e in enumerate(edges) if mask >> i & 1)
        for bits in range(16):
            S = {v for v in G if bits >> v & 1}
            valid = all(S.intersection(e) for e in G.edges())
            assert is_cover(G, S) == valid
            assert is_minimal(G, S) == (valid and all(
                not is_cover(G, S - {i}) for i in S))


@pytest.mark.parametrize("n", [0, 6])
def test_edgeless(n):
    G = nx.empty_graph(n)
    assert is_minimal(G, set())
    assert prune_to_minimal(G, set(G)) == set()


def test_components_and_loops():
    G = nx.Graph()
    G.add_edges_from([("a", (0, 1)), (UUID(int=3), 9), (7, 7)])
    G.add_node("isolated")
    S = prune_to_minimal(G, set(G))
    assert 7 in S and len(S) == 3 and "isolated" not in S
    assert is_minimal(G, S)


def test_star_order():
    G = nx.star_graph(5)
    assert prune_to_minimal(G, set(G), range(6)) == set(range(1, 6))
    assert prune_to_minimal(G, set(G), reversed(range(6))) == {0}
    assert not is_cover(G, {0, 9})
    with pytest.raises(ValueError):
        prune_to_minimal(G, set())
    with pytest.raises(ValueError):
        prune_to_minimal(G, {0}, [0, 0])
    with pytest.raises(ValueError):
        is_cover(nx.DiGraph(), set())
