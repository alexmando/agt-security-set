from fractions import Fraction
import networkx as nx
import numpy as np
import pytest
from hypothesis import given, settings, strategies as st
from secset.cover import is_minimal
from secset.strategic.fictitious import MODES, fictitious_play
from secset.strategic.game import SecuritySetGame


def reference_play(G, mode, turns, c, beta, state):
    """Replay the definition with full histories and exact fractions."""
    nodes = list(G)
    past = {v: [a] for v, a in zip(nodes, state)}

    def choose(v):
        expected = sum(Fraction(past[w].count(0), len(past[w])) if w != v else 1
                       for w in G[v])
        if beta * expected == c:
            return past[v][-1]
        return int(beta * expected > c)

    for _ in range(turns):
        if mode == "sync":
            for v, a in [(v, choose(v)) for v in nodes]:
                past[v].append(a)
        else:
            for v in nodes:
                past[v].append(choose(v))
    return past


@settings(max_examples=300, deadline=None)
@given(st.integers(0, 12), st.integers(0, 2**32-1), st.integers(0, 10),
       st.sampled_from(MODES), st.integers(0, 25), st.booleans(),
       st.sampled_from([(1, 2), (1, 1.25), (3, 4), (.3, 5), (1, 1), (2, 1)]))
def test_result_contract(n, seed, density, mode, max_iter, shuffled, costs):
    G = nx.gnp_random_graph(n, density / 10, seed=seed)
    if n and seed % 2:
        G.add_edge(0, 0)
    G = nx.relabel_nodes(G, {i: f"v{i}" for i in range(0, n, 2)})
    state = np.random.default_rng(seed).integers(0, 2, n).tolist()

    def run():
        rng = np.random.default_rng(seed) if shuffled else None
        return fictitious_play(G, mode, max_iter, *costs, rng, state)

    r = run()
    c, beta = costs
    assert r.is_pne is True
    assert beta <= c or is_minimal(G, r.S)
    steps, pure = r.metadata["repair_steps"], r.metadata["pure_before_repair"]
    assert pure == (steps == 0)
    assert pure or r.iterations == max_iter
    assert len(r.potential_trace) == 1 + r.iterations + steps
    final = SecuritySetGame(G, c, beta, [v in r.S for v in G])
    assert r.potential_trace[-1] == pytest.approx(final.potential())
    again = run()
    assert (again.S, again.potential_trace) == (r.S, r.potential_trace)


@settings(max_examples=200, deadline=None)
@given(st.integers(1, 9), st.integers(0, 2**32-1), st.integers(1, 10),
       st.sampled_from(MODES), st.sampled_from([(1, 2), (3, 4), (1, 1), (2, 1)]))
def test_matches_the_definition(n, seed, density, mode, costs):
    G = nx.gnp_random_graph(n, density / 10, seed=seed)
    if seed % 2:
        G.add_edge(0, 0)
    state = np.random.default_rng(seed).integers(0, 2, n).tolist()
    r = fictitious_play(G, mode, 20, *costs, state=state)
    past = reference_play(G, mode, r.iterations, *costs, state)
    for t in range(r.iterations + 1):
        game = SecuritySetGame(G, *costs, state=[past[v][t] for v in G])
        assert r.potential_trace[t] == pytest.approx(game.potential())
        # Play stops at the first pure equilibrium, not later.
        assert game.is_pne() == (t == r.iterations
                                 and r.metadata["pure_before_repair"])


def test_async_edge_settles_on_one_node():
    r = fictitious_play(nx.Graph([("A", "B")]), "async")
    assert r.S == {"A"} and r.iterations == 1
    assert r.metadata["pure_before_repair"] and r.metadata["repair_steps"] == 0


def test_sync_edge_oscillates_forever():
    G = nx.Graph([("A", "B")])
    past = reference_play(G, "sync", 6, 1, 2, [0, 0])
    assert past["A"] == past["B"] == [0, 1, 1, 0, 0, 1, 1]
    r = fictitious_play(G, "sync", max_iter=500)
    assert r.iterations == 500 and not r.metadata["pure_before_repair"]
    assert r.metadata["repair_steps"] == 1 and len(r.S) == 1


def test_starting_from_an_equilibrium_plays_no_turn():
    G = nx.star_graph(3)
    for mode in MODES:
        r = fictitious_play(G, mode, state=[0, 1, 1, 1])
        assert r.S == {1, 2, 3} and r.iterations == 0


@pytest.mark.parametrize("kwargs", [
    {"mode": "unknown"}, {"max_iter": -1}, {"state": [0, 1]}, {"c": 0}])
def test_invalid_input(kwargs):
    with pytest.raises(ValueError):
        fictitious_play(nx.path_graph(3), **kwargs)
