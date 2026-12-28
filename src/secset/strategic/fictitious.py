"""Fictitious Play: nodes best respond to how often each neighbor stayed out."""
from collections.abc import Iterable
import math
import time

import networkx as nx
import numpy as np

from ..types import Result
from .brd import run_brd
from .game import SecuritySetGame

MODES = ("sync", "async")


class _History:
    """Past actions of every node, summarized by how often it stayed out."""

    def __init__(self, game: SecuritySetGame):
        """The initial state counts as the first action of each node."""
        self.game = game
        self.turns = [1] * game.n
        self.times_out = [1 - action for action in game.s]
        self.frequency_out = [float(times) for times in self.times_out]
        # A self-loop is a neighbor that is always out, as in game.k.
        self.loops = [k - sum(1 - game.s[j] for j in game.neighbors[i])
                      for i, k in enumerate(game.k)]

    def best_response(self, i: int) -> int:
        """Best action of i if each neighbor stays out with its past frequency.

        Joining costs c, staying out costs beta times the expected number of
        outside neighbors. An indifferent node repeats its last action.
        """
        expected_out = self.loops[i] + sum(self.frequency_out[j]
                                           for j in self.game.neighbors[i])
        penalty = self.game.beta * expected_out
        if math.isclose(penalty, self.game.c):
            return self.game.s[i]
        return int(penalty > self.game.c)

    def play(self, i: int, action: int) -> None:
        """Let i play action and record it."""
        if action != self.game.s[i]:
            self.game.flip(i)
        self.turns[i] += 1
        self.times_out[i] += 1 - action
        self.frequency_out[i] = self.times_out[i] / self.turns[i]


def fictitious_play(G: nx.Graph, mode: str = "async", max_iter: int = 1000,
                    c: float = 1.0, beta: float = 2.0,
                    rng: np.random.Generator | None = None,
                    state: Iterable[int] | None = None) -> Result:
    """Run Fictitious Play on G, then repair the last profile with BRD if needed.

    In one turn every node plays once. With mode "sync" all nodes choose
    together, looking at the same past. With "async" they choose one after the
    other, and each already sees what the previous ones did in this turn. state
    lists one initial 0/1 action per node, in the iteration order of G. By
    default everyone starts out.

    rng shuffles the async order at every turn and drives the repair. Without
    it both follow the node order, so the run is deterministic.

    Play stops when the actions of a turn form a pure equilibrium, or after
    max_iter turns. In sync mode that profile would repeat forever. In async
    mode with a shuffled order, a longer run could occasionally leave it.
    Sync play may never get there: two adjacent nodes keep moving together,
    while their frequencies approach a mixed equilibrium.
    After the repair S is always a pure equilibrium, so a minimal cover if
    beta > c.

    iterations counts turns, without the initial state and the repair. The
    potential trace holds the initial value, one value per turn and one per
    repair move. metadata reports pure_before_repair and repair_steps.
    elapsed_time includes the repair.
    """
    if mode not in MODES:
        raise ValueError(f"Unknown mode: {mode}")
    if max_iter < 0:
        raise ValueError("max_iter must be nonnegative")

    start = time.perf_counter()
    game = SecuritySetGame(G, c, beta, state)
    history = _History(game)
    trace = [game.potential()]
    iterations = 0
    pure = game.is_pne()
    while not pure and iterations < max_iter:
        if mode == "sync":
            # Everyone chooses before anyone plays.
            actions = [history.best_response(i) for i in range(game.n)]
            for i, action in enumerate(actions):
                history.play(i, action)
        else:
            order = range(game.n) if rng is None else rng.permutation(game.n).tolist()
            for i in order:
                history.play(i, history.best_response(i))
        iterations += 1
        trace.append(game.potential())
        pure = game.is_pne()

    # run_brd makes no move when the profile is already an equilibrium.
    repair = run_brd(game, "round_robin" if rng is None else "random", rng)
    trace += repair[1:]
    elapsed = time.perf_counter() - start
    return Result(S=game.selected(), iterations=iterations, elapsed_time=elapsed,
                  potential_trace=trace, is_pne=game.is_pne(),
                  metadata={"method": "fictitious_play", "mode": mode,
                            "max_iter": max_iter, "c": c, "beta": beta,
                            "pure_before_repair": pure,
                            "repair_steps": len(repair) - 1})
