from fractions import Fraction
import networkx as nx
import numpy as np
import pytest
from hypothesis import given, settings, strategies as st
from secset.cover import is_minimal
from secset.strategic.game import SecuritySetGame
from secset.strategic.regret import MODES, _History, regret_matching


class ScriptedRng:
    """Generator whose random() returns the given values in order."""

    def __init__(self, *draws):
        self.draws = list(draws)

    def random(self):
        return self.draws.pop(0)


def reference_play(G, mode, turns, c, beta, state, rng):
    """Replay the definition, adding up one exact regret per node and turn."""
    nodes, now = list(G), dict(zip(G, state))
    past = {v: [a] for v, a in now.items()}
    regret = {v: [Fraction(0), Fraction(0)] for v in nodes}

    def choose(v):
        """Judge the last action against what the neighbors do now, then draw."""
        outside = sum(1 for w in G[v] if w == v or not now[w])
        cost = [Fraction(beta) * outside, Fraction(c)]
        for a in (0, 1):
            regret[v][a] += cost[now[v]] - cost[a]
        out, joining = (max(r, 0) for r in regret[v])
        p = joining / (out + joining) if out + joining else Fraction(1, 2)
        return int(rng.random() < p)

    for _ in range(turns):
        if mode == "sync":
            now = {v: choose(v) for v in nodes}
        else:
            for i in rng.permutation(len(nodes)).tolist():
                now[nodes[i]] = choose(nodes[i])
        for v in nodes:
            past[v].append(now[v])
    return past


@settings(max_examples=300, deadline=None)
@given(st.integers(0, 12), st.integers(0, 2**32-1), st.integers(0, 10),
       st.sampled_from(MODES), st.integers(0, 40), st.sampled_from([.3, .5, .8]),
       st.sampled_from([(1, 2), (1, 1.25), (3, 4), (.3, 5), (1, 1), (2, 1), (.3, .1)]))
def test_result_contract(n, seed, density, mode, max_iter, threshold, costs):
    G = nx.gnp_random_graph(n, density / 10, seed=seed)
    if n and seed % 2:
        G.add_edge(0, 0)
    G = nx.relabel_nodes(G, {i: f"v{i}" for i in range(0, n, 2)})
    state = np.random.default_rng(seed).integers(0, 2, n).tolist()

    def run():
        return regret_matching(G, mode, max_iter, threshold, *costs,
                               np.random.default_rng(seed), state)

    r = run()
    c, beta = costs
    assert r.is_pne is True
    assert beta <= c or is_minimal(G, r.S)
    steps, pure = r.metadata["repair_steps"], r.metadata["pure_before_repair"]
    assert pure == (steps == 0)
    assert r.iterations == max_iter or r.metadata["settled"]
    assert pure or not r.metadata["settled"]
    assert len(r.potential_trace) == 2 + r.iterations + steps
    final = SecuritySetGame(G, c, beta, [v in r.S for v in G])
    assert r.potential_trace[-1] == pytest.approx(final.potential())
    again = run()
    assert (again.S, again.potential_trace) == (r.S, r.potential_trace)


@settings(max_examples=300, deadline=None)
@given(st.integers(1, 9), st.integers(0, 2**32-1), st.integers(1, 10),
       st.sampled_from(MODES), st.sampled_from([(1, 2), (3, 4), (1, 1), (2, 1)]))
def test_matches_the_definition(n, seed, density, mode, costs):
    G = nx.gnp_random_graph(n, density / 10, seed=seed)
    if seed % 2:
        G.add_edge(0, 0)
    state = np.random.default_rng(seed).integers(0, 2, n).tolist()
    r = regret_matching(G, mode, 30, .5, *costs, np.random.default_rng(seed), state)
    # Play on after the stop: an early stop must not have changed the outcome.
    past = reference_play(G, mode, r.iterations + 20, *costs, state,
                          np.random.default_rng(seed))

    def potential(profile):
        return SecuritySetGame(G, *costs, state=profile).potential()

    for t in range(r.iterations + 1):
        assert r.potential_trace[t] == pytest.approx(potential([past[v][t] for v in G]))
    t = r.iterations + 1
    rounded = [int(2 * sum(past[v][:t]) >= t) for v in G]
    assert r.potential_trace[t] == pytest.approx(potential(rounded))
    assert r.metadata["pure_before_repair"] == \
        SecuritySetGame(G, *costs, state=rounded).is_pne()
    if r.metadata["settled"]:
        assert all(set(past[v][r.iterations:]) == {int(v in r.S)} for v in G)


def test_sync_edge_separates_by_chance():
    # Turn 1: both out. Turn 2: both join for sure. Turn 3: a coin each.
    G = nx.Graph([("A", "B")])
    history = _History(SecuritySetGame(G))
    assert history.regrets(0) == history.regrets(1) == (0, 1)
    r = regret_matching(G, "sync", rng=_with_brd(ScriptedRng(.9, .9, .2, .7)))
    assert r.S == {"A"} and r.iterations == 2 and r.metadata["settled"]
    assert r.potential_trace == [-2, -2, -1, -1]


def _with_brd(rng):
    # The final profile is an equilibrium, so BRD must not draw anything.
    rng.integers = None
    return rng


def test_probability_is_proportional_to_positive_regret():
    history = _History(SecuritySetGame(nx.empty_graph(1)))
    for regrets, p in [((1, 3), .75), ((-5, 2), 1), ((2, -5), 0),
                       ((0, 0), .5), ((-1, -2), .5)]:
        history.regrets = lambda i, regrets=regrets: regrets
        for draw in (0, .25, .4999, .5, .7499, .75, .9999):
            assert history.choose(0, ScriptedRng(draw)) == (draw < p)


def test_exactly_half_of_the_turns_counts_as_in():
    # Both start out and join in the only turn, so each is in for half of them.
    # The third potential is that of the rounded profile.
    G = nx.Graph([("A", "B")])
    for threshold, rounded in [(.5, -2), (.51, -3)]:  # both in, both out
        r = regret_matching(G, "sync", 1, threshold, beta=3,
                            rng=np.random.default_rng(0))
        assert r.potential_trace == [-3, -2, rounded, -1]
        assert not r.metadata["pure_before_repair"]
        assert r.metadata["repair_steps"] == 1 and len(r.S) == 1


@pytest.mark.parametrize("kwargs", [
    {"mode": "unknown"}, {"max_iter": -1}, {"state": [0, 1]}, {"c": 0},
    {"threshold": 0}, {"threshold": 1}, {"rng": None}])
def test_invalid_input(kwargs):
    with pytest.raises(ValueError):
        regret_matching(nx.path_graph(3), **{"rng": np.random.default_rng(0), **kwargs})
