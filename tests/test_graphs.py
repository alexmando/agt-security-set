import json
import networkx as nx
import numpy as np
import pytest
from secset import Result
from secset.graphs import generate_graph, relabel_to_int, restore_labels


@pytest.mark.parametrize("kind,kwargs,edges", [
    ("regular", {"d": 3}, 30), ("er", {"k": 4}, None),
    ("ba", {"m": 2}, 36), ("ws", {"k": 4, "p": .1}, 40),
    ("tree", {}, 19), ("grid", {"rows": 4}, 31),
    ("star", {}, 19), ("clique", {}, 190), ("path", {}, 19),
    ("bipartite", {"left": 4}, 64)])
def test_families(kind, kwargs, edges):
    G = generate_graph(kind, 20, seed=42, **kwargs)
    H = generate_graph(kind, 20, rng=np.random.default_rng(42), **kwargs)
    assert nx.utils.graphs_equal(G, H)
    assert len(G) == 20 and not G.is_directed() and not G.is_multigraph()
    assert not nx.number_of_selfloops(G)
    if edges is not None:
        assert G.number_of_edges() == edges
    if kind == "regular":
        assert all(d == 3 for _, d in G.degree())
    if kind in {"tree", "grid", "bipartite"}:
        assert nx.is_bipartite(G)
    if kind == "tree":
        assert nx.is_tree(G)
    indexed, labels, mapping = relabel_to_int(G)
    assert set(indexed) == set(range(20))
    assert restore_labels(set(indexed), labels) == set(G)


def test_mixed_labels():
    G = nx.path_graph(["s", (1, 2), 99, -4])
    H, labels, mapping = relabel_to_int(G)
    assert restore_labels({mapping["s"], mapping[99]}, labels) == {"s", 99}
    assert nx.utils.graphs_equal(nx.relabel_nodes(H, dict(enumerate(labels))), G)


def test_result():
    a, b = Result({2, "a"}, 0, 0.), Result(set(), 0, 0.)
    a.metadata["seed"] = 42
    a.potential_trace.append(1.)
    assert not b.metadata and not b.potential_trace and b.is_pne is None
    assert set(json.loads(a.to_dict()["S"])) == a.S
    assert json.loads(a.to_dict()["metadata"]) == a.metadata
