from itertools import product
import networkx as nx
import numpy as np
import pytest
from hypothesis import given, settings, strategies as st
from secset.cover import is_cover, is_minimal
from secset.strategic.game import SecuritySetGame


def check_counters(game, G):
    """Compare the incremental state with a computation from the definitions."""
    S = game.selected()
    U = sum(u not in S and v not in S for u, v in G.edges())
    assert game.size == len(S) and game.uncovered == U
    assert game.potential() == pytest.approx(-game.c * len(S) - game.beta * U)
    for v, i in game.index.items():
        k = sum(w == v or w not in S for w in G[v])
        assert game.k[i] == k
        assert game.payoff(i) == pytest.approx(
            -game.c if v in S else -game.beta * k)


@settings(max_examples=200, deadline=None)
@given(st.integers(1, 12), st.integers(0, 2**32-1), st.integers(0, 10),
       st.sampled_from([(1, 2), (1, 1), (2, 1), (.3, .1)]))
def test_moves(n, seed, density, costs):
    rng = np.random.default_rng(seed)
    G = nx.gnp_random_graph(n, density / 10, seed=seed)
    if seed % 2:
        G.add_edge(0, 0)
    G = nx.relabel_nodes(G, {i: (i, "x") for i in range(0, n, 2)})
    game = SecuritySetGame(G, *costs, state=rng.integers(0, 2, n))
    check_counters(game, G)
    for i in rng.integers(0, n, 15):
        phi, u, gain = game.potential(), game.payoff(i), game.gain(i)
        game.flip(i)
        check_counters(game, G)
        assert game.potential() - phi == pytest.approx(gain)
        assert game.payoff(i) - u == pytest.approx(gain)


@pytest.mark.parametrize("G", [
    nx.path_graph(5), nx.star_graph(4), nx.cycle_graph(5), nx.complete_graph(4),
    nx.empty_graph(3), nx.Graph([("a", "b"), ("b", "b"), ("c", "d")])])
def test_pne_iff_minimal_cover(G):
    for state in product((0, 1), repeat=len(G)):
        game = SecuritySetGame(G, state=state)
        assert game.is_pne() == is_minimal(G, game.selected())


def test_path_example():
    # A - B - C - D, one visit each in the order B, A, C, D.
    G = nx.Graph([("A", "B"), ("B", "C"), ("C", "D")])
    game = SecuritySetGame(G)
    trace = [game.potential()]
    for v in "BACD":
        i = game.index[v]
        if game.best_response(i) != game.s[i]:
            game.flip(i)
        trace.append(game.potential())
    assert trace == [-6, -3, -3, -2, -2]
    assert game.selected() == {"B", "C"} and game.is_pne()


def test_beta_not_above_c():
    # beta < c on a single edge: nobody joins and the edge stays uncovered.
    G = nx.path_graph(2)
    game = SecuritySetGame(G, c=2, beta=1)
    assert game.is_pne() and not is_cover(G, game.selected())
    # A node with enough outside neighbors joins even when beta < c.
    assert SecuritySetGame(nx.star_graph(3), c=2, beta=1).best_response(0) == 1


@pytest.mark.parametrize("c,beta,leaves", [(1, 1, 1), (.3, .1, 3)])
def test_indifferent_node_keeps_action(c, beta, leaves):
    G = nx.star_graph(leaves)
    for action in (0, 1):
        game = SecuritySetGame(G, c, beta, [action] + [0] * leaves)
        assert game.best_response(0) == action


def test_invalid_input():
    G = nx.path_graph(3)
    for state in ([0, 1], [0, 1, 2]):
        with pytest.raises(ValueError):
            SecuritySetGame(G, state=state)
    for c, beta in ((0, 1), (1, -1), (float("nan"), 1), (1, float("inf"))):
        with pytest.raises(ValueError):
            SecuritySetGame(G, c, beta)
    with pytest.raises(ValueError):
        SecuritySetGame(nx.DiGraph())
