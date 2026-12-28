import networkx as nx
import numpy as np
import pytest
from hypothesis import given, settings, strategies as st
from secset.cover import is_minimal
from secset.strategic.brd import ORDERS, best_response_dynamics, run_brd
from secset.strategic.game import SecuritySetGame


@settings(max_examples=300, deadline=None)
@given(st.integers(0, 14), st.integers(0, 2**32-1), st.integers(0, 10),
       st.sampled_from([*ORDERS, "custom"]),
       st.sampled_from(["zeros", "ones", "random"]),
       st.sampled_from([(1, 2), (1, 1.25), (3, 4), (.3, 5)]))
def test_reaches_minimal_cover_within_bound(n, seed, density, order, init, costs):
    G = nx.gnp_random_graph(n, density / 10, seed=seed)
    if n and seed % 2:
        G.add_edge(0, 0)
    G = nx.relabel_nodes(G, {i: f"v{i}" for i in range(0, n, 2)})
    c, beta = costs
    if order == "custom":
        order = sorted(G, key=G.degree)
    r = best_response_dynamics(G, c, beta, order, init, np.random.default_rng(seed))
    assert r.is_pne is True and is_minimal(G, r.S)
    assert len(r.potential_trace) == r.iterations + 1
    step = min(c, beta - c)
    assert all(b - a >= step - 1e-9
               for a, b in zip(r.potential_trace, r.potential_trace[1:]))
    bound = (c * n + beta * G.number_of_edges()) / step
    assert r.iterations <= bound + 1e-9
    again = best_response_dynamics(G, c, beta, order, init,
                                   np.random.default_rng(seed))
    assert (again.S, again.potential_trace) == (r.S, r.potential_trace)


@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("c,beta", [(1, 1), (2, 1), (.3, .1)])
def test_terminates_when_beta_not_above_c(order, c, beta):
    G = nx.gnp_random_graph(30, .2, seed=1)
    r = best_response_dynamics(G, c, beta, order, "random", np.random.default_rng(1))
    assert r.is_pne


def test_most_unhappy_first_picks_the_largest_gain():
    G = nx.gnp_random_graph(40, .15, seed=3)
    state = np.random.default_rng(3).integers(0, 2, 40).tolist()
    trace = run_brd(SecuritySetGame(G, state=state), "most_unhappy_first")
    slow, expected = SecuritySetGame(G, state=state), []
    while not slow.is_pne():
        i = max(range(slow.n), key=slow.gain)
        expected.append(slow.gain(i))
        slow.flip(i)
    assert np.diff(trace).tolist() == expected


def test_random_is_uniform_over_unhappy_nodes():
    # The first mover on an edge stays in S, so each end should win half the time.
    G, rng = nx.path_graph(2), np.random.default_rng(0)
    wins = sum(best_response_dynamics(G, rng=rng).S == {0} for _ in range(2000))
    assert 900 < wins < 1100


def test_star_and_path_examples():
    star = nx.star_graph(3)
    assert best_response_dynamics(star, order="most_unhappy_first").S == {0}
    r = best_response_dynamics(star, order=[1, 2, 3, 0])
    assert r.S == {1, 2, 3} and r.iterations == 3
    path = nx.Graph([("A", "B"), ("B", "C"), ("C", "D")])
    r = best_response_dynamics(path, order=list("BACD"))
    assert r.S == {"B", "C"} and r.potential_trace == [-6, -3, -2]


@pytest.mark.parametrize("kwargs", [
    {"order": "random"}, {"order": "unknown"}, {"order": [0, 1]},
    {"order": [0, 1, 1]}, {"order": "round_robin", "init_state": "random"},
    {"order": "round_robin", "init_state": "unknown"}])
def test_invalid_input(kwargs):
    with pytest.raises(ValueError):
        best_response_dynamics(nx.path_graph(3), **kwargs)
