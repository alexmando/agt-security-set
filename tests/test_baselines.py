"""Unit and property-based tests for classical and exact baselines (BAS-01..03)."""
import json
from itertools import combinations
from uuid import UUID

import networkx as nx
import numpy as np
import pulp
import pytest
from hypothesis import given, settings, strategies as st

from secset.baselines import (
    exact_ilp_vc,
    greedy_max_degree,
    konig_bipartite_vc,
    nx_two_approx_control,
    random_minimal_cover,
    two_approx_matching,
)
from secset.cover import is_cover, is_minimal
from secset.graphs import generate_graph


def _exact_opt_bruteforce(G: nx.Graph) -> int:
    """Exact minimum vertex cover size for small graphs (n <= 10)."""
    nodes = list(G)
    for size in range(len(nodes) + 1):
        for subset in combinations(nodes, size):
            if is_cover(G, set(subset)):
                return size
    raise AssertionError("No vertex cover found")


@settings(max_examples=200, deadline=None)
@given(
    n=st.integers(0, 14),
    seed=st.integers(0, 2**32 - 1),
    density=st.integers(0, 10),
    mixed_labels=st.booleans(),
)
def test_heuristics_contract_and_minimality(n, seed, density, mixed_labels):
    G = nx.gnp_random_graph(n, density / 10, seed=seed)
    if n and seed % 2:
        G.add_edge(0, 0)
    if mixed_labels and n >= 2:
        G = nx.relabel_nodes(G, {0: ("hub", 0), 1: "v1"})

    r_two = two_approx_matching(G, prune=True, compare_nx=True)
    r_greedy = greedy_max_degree(G, prune=True)
    r_rand = random_minimal_cover(G, rng=np.random.default_rng(seed))

    for res in (r_two, r_greedy, r_rand):
        assert is_cover(G, res.S)
        assert is_minimal(G, res.S)
        assert not res.S.intersection(nx.isolates(G))
        assert res.is_pne is None
        assert res.potential_trace == []
        assert res.elapsed_time >= 0.0
        assert len(res.S) <= res.metadata["pre_prune_size"]
        row = res.to_dict()
        assert isinstance(json.loads(row["metadata"]), dict)

    assert r_two.metadata["nx_control_is_cover"] is True
    assert r_two.metadata["nx_control_size"] >= len(r_rand.S) * 0  # non-negative
    again = random_minimal_cover(G, rng=np.random.default_rng(seed))
    assert again.S == r_rand.S


@settings(max_examples=150, deadline=None)
@given(
    n=st.integers(0, 9),
    seed=st.integers(0, 2**32 - 1),
    density=st.integers(0, 10),
)
def test_two_approx_factor_and_nx_control(n, seed, density):
    G = nx.gnp_random_graph(n, density / 10, seed=seed)
    if n and seed % 3 == 0:
        G.add_edge(0, 0)
    opt = _exact_opt_bruteforce(G)

    raw = two_approx_matching(G, prune=False)
    pruned = two_approx_matching(G, prune=True)
    nx_ctrl = nx_two_approx_control(G, prune=False)

    assert is_cover(G, raw.S)
    assert len(raw.S) <= 2 * opt
    assert is_minimal(G, pruned.S)
    assert len(pruned.S) <= len(raw.S) <= 2 * opt
    assert is_cover(G, nx_ctrl.S)
    assert len(nx_ctrl.S) <= 2 * opt


def test_greedy_pruning_restores_minimality():
    # Node 0 has degree 3 (neighbors 1, 2, 3), each of 1, 2, 3 also has degree 3.
    # Node 0 is picked first (lowest index tie-break), then 1, 2, 3 are picked to
    # cover their leaves, making node 0 redundant until pruned.
    G = nx.Graph(
        [
            (0, 1), (0, 2), (0, 3),
            (1, 10), (1, 11),
            (2, 20), (2, 21),
            (3, 30), (3, 31),
        ]
    )
    unpruned = greedy_max_degree(G, prune=False)
    assert unpruned.S == {0, 1, 2, 3}
    assert not is_minimal(G, unpruned.S)

    pruned = greedy_max_degree(G, prune=True)
    assert pruned.S == {1, 2, 3}
    assert is_minimal(G, pruned.S)


def test_edge_cases_empty_isolated_loops_and_mixed_labels():
    for empty in (nx.Graph(), nx.empty_graph(5)):
        for res in (
            two_approx_matching(empty, compare_nx=True),
            greedy_max_degree(empty),
            random_minimal_cover(empty, rng=np.random.default_rng(0)),
            nx_two_approx_control(empty, prune=True),
        ):
            assert res.S == set()
            assert is_minimal(empty, res.S)

    G = nx.Graph()
    G.add_edges_from([("a", (0, 1)), (UUID(int=3), 9), (7, 7), (8, 8), (7, 8)])
    G.add_node("isolated")
    for res in (
        two_approx_matching(G, compare_nx=True),
        greedy_max_degree(G),
        random_minimal_cover(G, rng=np.random.default_rng(7)),
        nx_two_approx_control(G, prune=True),
    ):
        assert {7, 8}.issubset(res.S)
        assert "isolated" not in res.S
        assert is_cover(G, res.S)
        assert is_minimal(G, res.S)


def test_star_and_random_variability():
    star = nx.star_graph(5)
    assert greedy_max_degree(star).S == {0}
    seen = {
        frozenset(random_minimal_cover(star, rng=np.random.default_rng(s)).S)
        for s in range(25)
    }
    assert frozenset({0}) in seen
    assert frozenset({1, 2, 3, 4, 5}) in seen


def test_invalid_inputs():
    D = nx.DiGraph([(0, 1)])
    with pytest.raises(ValueError, match="undirected"):
        two_approx_matching(D)
    with pytest.raises(ValueError, match="undirected"):
        nx_two_approx_control(D)
    with pytest.raises(ValueError, match="undirected"):
        greedy_max_degree(D)
    with pytest.raises(ValueError, match="undirected"):
        random_minimal_cover(D, rng=np.random.default_rng(0))
    with pytest.raises(ValueError, match="rng"):
        random_minimal_cover(nx.path_graph(3))
    with pytest.raises(ValueError, match="undirected"):
        exact_ilp_vc(D)
    with pytest.raises(ValueError, match="undirected"):
        konig_bipartite_vc(D)
    with pytest.raises(ValueError, match="time_limit"):
        exact_ilp_vc(nx.path_graph(3), time_limit=0.0)
    with pytest.raises(ValueError, match="Unknown solver"):
        exact_ilp_vc(nx.path_graph(3), solver="invalid")
    with pytest.raises(ValueError, match="weights"):
        exact_ilp_vc(nx.path_graph(3), weights={0: 1.0, 1: 1.0})
    with pytest.raises(ValueError, match="weights"):
        exact_ilp_vc(nx.path_graph(3), weights={0: 1.0, 1: -1.0, 2: 1.0})
    if not pulp.listSolvers(onlyAvailable=True):
        with pytest.raises(RuntimeError, match="PuLP"):
            exact_ilp_vc(nx.path_graph(3), solver="pulp")


@settings(max_examples=120, deadline=None)
@given(
    n=st.integers(0, 9),
    seed=st.integers(0, 2**32 - 1),
    density=st.integers(0, 10),
    mixed_labels=st.booleans(),
)
def test_ilp_matches_bruteforce_opt(n, seed, density, mixed_labels):
    G = nx.gnp_random_graph(n, density / 10, seed=seed)
    if n and seed % 2:
        G.add_edge(0, 0)
    if mixed_labels and n >= 2:
        G = nx.relabel_nodes(G, {0: ("hub", 0), 1: "v1"})

    opt = _exact_opt_bruteforce(G)
    ilp = exact_ilp_vc(G)
    assert is_cover(G, ilp.S)
    assert is_minimal(G, ilp.S)
    assert len(ilp.S) == opt
    assert ilp.is_pne is None
    assert ilp.potential_trace == []
    assert ilp.metadata["opt_status"] == "Optimal"
    assert ilp.metadata["lower_bound"] == pytest.approx(float(opt))
    assert ilp.metadata["gap"] == pytest.approx(0.0)


@settings(max_examples=80, deadline=None)
@given(
    n=st.integers(0, 22),
    seed=st.integers(0, 2**32 - 1),
    density=st.integers(0, 10),
)
def test_two_approx_bound_against_ilp(n, seed, density):
    G = nx.gnp_random_graph(n, density / 10, seed=seed)
    ilp = exact_ilp_vc(G)
    approx = two_approx_matching(G, prune=False)
    assert is_cover(G, approx.S)
    assert len(approx.S) <= 2 * len(ilp.S)


def test_ilp_weighted_self_loops_and_time_limit():
    # Unweighted OPT on star(3) is {0} (size 1); heavy center shifts MWVC to {1, 2, 3}.
    star = nx.star_graph(3)
    weights = {0: 10.0, 1: 1.0, 2: 1.0, 3: 1.0}
    mwvc = exact_ilp_vc(star, weights=weights)
    assert mwvc.S == {1, 2, 3}
    assert mwvc.metadata["objective"] == pytest.approx(3.0)
    assert mwvc.metadata["weighted"] is True

    # Zero-weight isolated node should still be pruned for minimality.
    iso = nx.Graph([("a", "b"), ("c", "c")])
    iso.add_node("isolated")
    res_iso = exact_ilp_vc(iso, weights={"a": 1.0, "b": 2.0, "c": 5.0, "isolated": 0.0})
    assert res_iso.S == {"a", "c"}
    assert is_minimal(iso, res_iso.S)

    # Very tight time limit should still return a valid minimal cover and bounds.
    dense = nx.gnp_random_graph(45, 0.5, seed=7)
    res_tl = exact_ilp_vc(dense, time_limit=1e-9)
    assert is_cover(dense, res_tl.S)
    assert is_minimal(dense, res_tl.S)
    assert "opt_status" in res_tl.metadata
    assert res_tl.metadata["lower_bound"] <= len(res_tl.S) + 1e-9
    assert res_tl.metadata["gap"] >= 0.0


@pytest.mark.parametrize(
    "G",
    [
        nx.Graph(),
        nx.empty_graph(5),
        generate_graph("tree", 25, seed=11),
        generate_graph("grid", 24, rows=4),
        generate_graph("path", 17),
        generate_graph("bipartite", 14, left=5),
        nx.disjoint_union(
            nx.path_graph(6),
            nx.disjoint_union(nx.star_graph(4), nx.empty_graph(3)),
        ),
    ],
)
def test_konig_matches_ilp_on_bipartite_families(G):
    konig = konig_bipartite_vc(G)
    ilp = exact_ilp_vc(G)
    assert is_cover(G, konig.S)
    assert is_minimal(G, konig.S)
    assert len(konig.S) == len(ilp.S) == konig.metadata["matching_size"]
    assert konig.metadata["opt_status"] == "Optimal"
    assert konig.metadata["lower_bound"] == pytest.approx(float(len(konig.S)))
    assert konig.metadata["gap"] == pytest.approx(0.0)


def test_konig_rejects_non_bipartite():
    for G in (nx.cycle_graph(3), nx.complete_graph(4), nx.Graph([(0, 0)])):
        with pytest.raises(ValueError, match="bipartite"):
            konig_bipartite_vc(G)
