"""Part 1 as a whole: the theorems hold in the code and every solver is valid."""
from itertools import combinations
import networkx as nx
import numpy as np
import pytest
from hypothesis import given, settings, strategies as st
from secset.cover import is_cover, is_minimal
from secset.strategic.brd import ORDERS, best_response_dynamics
from secset.strategic.fictitious import fictitious_play
from secset.strategic.game import SecuritySetGame
from secset.strategic.regret import regret_matching


@st.composite
def networks(draw, max_nodes=10):
    """Any simple graph. Edges are drawn one by one, so failures shrink well."""
    n = draw(st.integers(1, max_nodes))
    G = nx.empty_graph(n)
    pairs = list(combinations(range(n), 2))
    if pairs:
        G.add_edges_from(draw(st.lists(st.sampled_from(pairs), unique=True)))
    return G


amounts = st.floats(0.1, 10)
seeds = st.integers(0, 2**32 - 1)


# 1. Theorem 1: the pure equilibria are exactly the minimal covers.

def all_subsets(G):
    return [set(S) for r in range(len(G) + 1) for S in combinations(G, r)]


def is_equilibrium(G, S):
    """Definition of equilibrium: no node earns more by switching alone."""
    game = SecuritySetGame(G, state=[int(v in S) for v in G])
    for i in range(game.n):
        before = game.payoff(i)
        game.flip(i)
        after = game.payoff(i)
        game.flip(i)
        if after > before:
            return False
    return True


def is_minimal_cover(G, S):
    """Definition of minimal: S is a cover, S without any one node is not."""
    def covers(T):
        return all(u in T or v in T for u, v in G.edges())
    return covers(S) and not any(covers(S - {v}) for v in S)


def check_theorem_1(G):
    """Compare the two definitions on all 2^n profiles. Return the equilibria."""
    equilibria = []
    for S in all_subsets(G):
        game = SecuritySetGame(G, state=[int(v in S) for v in G])
        expected = is_minimal_cover(G, S)
        assert is_equilibrium(G, S) == expected, S
        # The fast checks used by the solvers must agree with the definitions.
        assert game.is_pne() == is_minimal(G, S) == expected, S
        if expected:
            equilibria.append(S)
    return equilibria


def test_theorem_1_small_examples():
    path = nx.Graph([("A", "B"), ("B", "C")])
    assert check_theorem_1(path) == [{"B"}, {"A", "C"}]
    edge_and_isolated = nx.Graph([("A", "B")])
    edge_and_isolated.add_node("D")
    assert check_theorem_1(edge_and_isolated) == [{"A"}, {"B"}]


# The number of equilibria is known by hand, so the check cannot pass emptily.
@pytest.mark.parametrize("G,count", [
    pytest.param(nx.star_graph(9), 2, id="star: center or all leaves"),
    pytest.param(nx.complete_graph(10), 10, id="clique: all but one"),
    pytest.param(nx.complete_bipartite_graph(5, 5), 2, id="bipartite: one side"),
    pytest.param(nx.disjoint_union(nx.complete_graph(5), nx.complete_graph(5)),
                 25, id="two cliques: 5 x 5"),
    pytest.param(nx.disjoint_union(nx.star_graph(5), nx.empty_graph(4)),
                 2, id="star and isolated nodes"),
    pytest.param(nx.empty_graph(10), 1, id="only isolated nodes: empty set"),
])
def test_theorem_1_with_ten_nodes(G, count):
    assert len(G) == 10
    assert len(check_theorem_1(G)) == count


def test_theorem_1_on_every_network_up_to_five_nodes():
    # The atlas lists every graph once, up to renaming the nodes.
    graphs = [G for G in nx.graph_atlas_g() if len(G) <= 5]
    assert len(graphs) == 53
    for G in graphs:
        assert check_theorem_1(G)  # at least one equilibrium always exists


# 2. Exact potential: one move changes Phi as much as the payoff of the mover.

@settings(max_examples=300, deadline=None)
@given(networks(), amounts, amounts, st.data())
def test_potential_is_exact(G, c, beta, data):
    # c and beta are independent here: beta <= c is included.
    state = data.draw(st.lists(st.integers(0, 1), min_size=len(G), max_size=len(G)))
    game = SecuritySetGame(G, c, beta, state)
    for i in range(game.n):
        phi, u = game.potential(), game.payoff(i)
        game.flip(i)
        assert abs((game.potential() - phi) - (game.payoff(i) - u)) < 1e-9
        game.flip(i)  # back to the same profile, to try the next node


# 3. BRD stops within (c n + beta m) / min(c, beta - c) moves.

@pytest.mark.parametrize("order", ORDERS)
@settings(max_examples=200, deadline=None)
@given(G=networks(), init=st.sampled_from(["zeros", "ones", "random"]),
       c=amounts, margin=amounts, seed=seeds)
def test_brd_bound(order, G, init, c, margin, seed):
    n, m = len(G), G.number_of_edges()
    r = best_response_dynamics(G, order=order, init_state=init,
                               rng=np.random.default_rng(seed))
    assert r.iterations <= n + 2 * m  # default costs, c = 1 and beta = 2

    beta = c + margin
    r = best_response_dynamics(G, c, beta, order, init, np.random.default_rng(seed))
    assert r.iterations <= (c * n + beta * m) / min(c, beta - c) + 1e-9


# 4. Every solver returns a minimal cover, repaired or not.

SOLVERS = {
    **{f"brd {order}": lambda G, c, beta, turns, rng, order=order:
       best_response_dynamics(G, c, beta, order, "random", rng)
       for order in ORDERS},
    **{f"fictitious play {mode}": lambda G, c, beta, turns, rng, mode=mode:
       fictitious_play(G, mode, turns, c, beta, rng)
       for mode in ("sync", "async")},
    **{f"regret matching {mode}": lambda G, c, beta, turns, rng, mode=mode:
       regret_matching(G, mode, turns, c=c, beta=beta, rng=rng)
       for mode in ("sync", "async")},
}


@pytest.mark.parametrize("solver", SOLVERS)
@settings(max_examples=200, deadline=None)
@given(G=networks(), c=amounts, margin=amounts, turns=st.integers(0, 30), seed=seeds)
def test_solvers_return_minimal_covers(solver, G, c, margin, turns, seed):
    # Few turns often leave FP and RM out of equilibrium, so BRD must repair.
    r = SOLVERS[solver](G, c, c + margin, turns, np.random.default_rng(seed))
    assert is_cover(G, r.S)
    assert is_minimal(G, r.S)
    assert r.is_pne is True
